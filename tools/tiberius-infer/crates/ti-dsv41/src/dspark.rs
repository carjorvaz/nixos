use std::ffi::c_void;
use std::io;
use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

use ti_cuda::cublas::CublasHandle;
use ti_cuda::{
    CudaBuffer, CudaContext, CudaEvent, CudaFunction, CudaGraphExec, CudaModule, CudaPinnedBuffer,
    CudaStream, CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_32F,
};
use ti_format::gguf::{GgmlType, GgufArray, GgufModel, GgufValue};

use crate::config::Dsv41RuntimeConfig;
use crate::cpu_iq::repack_r4::{
    madvise_willneed, r4_n_groups, R4IdlePauseGuard, ThpArena, DEFAULT_R4_MAX_MIB,
};
use crate::cpu_iq::{
    eval_routed_expert_mt, fmadd_scaled_f32, swiglu_clamp_inplace, Dsv41CpuPool,
};
use crate::kv::{DSV41_HEAD_DIM, DSV41_MAX_SPEC_M};
use crate::moe::LayerMoERef;
use crate::ptx::load_or_compile_dsv41_ptx;
use crate::quants::{
    bf16_to_f32, dequantize_row_q5_k, dequantize_row_q8_0, quantize_row_q8_k, BlockQ8K, QK_K,
};
use crate::runtime::Dsv41Runtime;
use crate::suffix::{SuffixDraftPlan, SuffixDrafter, VerifyCostModel};
use crate::vcache::{fadvise_dontneed_file, fadvise_sequential_file, madvise_dontneed};

pub const DSPARK_NUM_LAYERS: usize = 3;
pub const DSPARK_BLOCK_SIZE: usize = 5;
pub const DSPARK_TARGET_LAYERS: [usize; DSPARK_NUM_LAYERS] = [37, 38, 39];
pub const DSPARK_NOISE_TOKEN_ID: i32 = 128_799;
pub const DSPARK_SLIDING_WINDOW: usize = 128;
pub const DSPARK_MARKOV_RANK: usize = 256;
pub const DSPARK_HIDDEN: usize = 5120;
pub const DSPARK_MAIN_HIDDEN_DIM: usize = DSPARK_NUM_LAYERS * DSPARK_HIDDEN;
pub const DSPARK_CONF_PROJ_DIM: usize = DSPARK_HIDDEN + DSPARK_MARKOV_RANK;
pub const DSPARK_VOCAB_SIZE: usize = 129_280;
pub const DSPARK_PRUNED_VOCAB_SIZE: usize = 32_768;
pub const DSPARK_CAPTURE_MAX_M: usize = 256;
pub const DSPARK_HISTORY_RING_SLOTS: usize = 512;
pub const DSPARK_LOGIT_COMPACT_CAP: usize = 1024;
pub const DSPARK_HYBRID_TARGET_R4_MAX_MIB: usize = 8_192;
const DSPARK_LOGIT_REDUCE_BLOCKS: usize = 256;
pub const DSPARK_KV_RING_BYTES: usize =
    DSPARK_NUM_LAYERS * DSPARK_SLIDING_WINDOW * DSV41_HEAD_DIM * 2;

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
            expert_gating_func: 4,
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

    #[inline]
    pub fn total_routed_experts(&self) -> usize {
        self.block_count * self.n_expert
    }
}

#[derive(Clone, Debug)]
pub struct DsparkTensorSpec {
    pub name: String,
    pub ggml_type: GgmlType,
    pub nbytes: usize,
    pub dims: Vec<u64>,
}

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

pub fn dspark_use_q2_k_r4() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| Dsv41RuntimeConfig::from_env_or_default().dspark_q2k_r4)
}

pub fn dspark_use_q8_0_soa() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| Dsv41RuntimeConfig::from_env_or_default().dspark_q8_soa)
}

pub fn dspark_use_graphs() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| Dsv41RuntimeConfig::from_env_or_default().dspark_graphs)
}

pub fn dspark_profile_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| Dsv41RuntimeConfig::from_env_or_default().dspark_profile)
}

pub fn dspark_prefault_mmap() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| Dsv41RuntimeConfig::from_env_or_default().dspark_prefault)
}

pub fn dspark_use_woa_f16() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| Dsv41RuntimeConfig::from_env_or_default().dspark_woa_f16)
}

pub fn dspark_lazy_head_thresh() -> f32 {
    static THRESH: OnceLock<f32> = OnceLock::new();
    *THRESH.get_or_init(|| Dsv41RuntimeConfig::from_env_or_default().dspark_lazy_head_thresh)
}

pub fn repack_q8_0_to_f16_into(raw: &[u8], out: &mut Vec<u8>) {
    debug_assert_eq!(raw.len() % 34, 0);
    let n_blks = raw.len() / 34;
    out.resize(n_blks * 64, 0);
    for b in 0..n_blks {
        let src = &raw[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
        let dst = &mut out[b * 64..(b + 1) * 64];
        for i in 0..32 {
            let h = f32_to_f16(d * ((src[2 + i] as i8) as f32));
            let hb = h.to_le_bytes();
            dst[2 * i] = hb[0];
            dst[2 * i + 1] = hb[1];
        }
    }
}

pub fn repack_q8_0_to_soa_into(raw: &[u8], out: &mut Vec<u8>) {
    debug_assert_eq!(raw.len() % 34, 0);
    let n_blks = raw.len() / 34;
    out.resize(raw.len(), 0);
    let (qs_out, d_out) = out.split_at_mut(n_blks * 32);
    for b in 0..n_blks {
        let src = &raw[b * 34..(b + 1) * 34];
        d_out[b * 2..b * 2 + 2].copy_from_slice(&src[0..2]);
        qs_out[b * 32..(b + 1) * 32].copy_from_slice(&src[2..34]);
    }
}

pub fn repack_q8_0_grouped_to_soa_into(raw: &[u8], n_groups: usize, out: &mut Vec<u8>) {
    debug_assert!(n_groups > 0 && raw.len() % n_groups == 0);
    let grp_bytes = raw.len() / n_groups;
    debug_assert_eq!(grp_bytes % 34, 0);
    let n_blks_g = grp_bytes / 34;
    out.resize(raw.len(), 0);
    for g in 0..n_groups {
        let src_g = &raw[g * grp_bytes..(g + 1) * grp_bytes];
        let dst_g = &mut out[g * grp_bytes..(g + 1) * grp_bytes];
        let (qs_out, d_out) = dst_g.split_at_mut(n_blks_g * 32);
        for b in 0..n_blks_g {
            let src = &src_g[b * 34..(b + 1) * 34];
            d_out[b * 2..b * 2 + 2].copy_from_slice(&src[0..2]);
            qs_out[b * 32..(b + 1) * 32].copy_from_slice(&src[2..34]);
        }
    }
}

fn repack_q8_0_to_f16_into_par(raw: &[u8], out: &mut Vec<u8>, pool: &Dsv41CpuPool) {
    debug_assert_eq!(raw.len() % 34, 0);
    let n_blks = raw.len() / 34;
    if n_blks < 2048 {
        repack_q8_0_to_f16_into(raw, out);
        return;
    }
    out.resize(n_blks * 64, 0);
    const CHUNK_BLKS: usize = 512;
    let n_chunks = (n_blks + CHUNK_BLKS - 1) / CHUNK_BLKS;
    struct Ctx {
        src: usize,
        dst: usize,
        n_blks: usize,
    }
    let ctx = Ctx {
        src: raw.as_ptr() as usize,
        dst: out.as_mut_ptr() as usize,
        n_blks,
    };
    pool.parallel_for(n_chunks, &ctx, |c, ci| {
        let b0 = ci * CHUNK_BLKS;
        let b1 = (b0 + CHUNK_BLKS).min(c.n_blks);
        // SAFETY: each chunk owns disjoint 34-byte input blocks and 64-byte output blocks.
        unsafe {
            let sp = c.src as *const u8;
            let dp = c.dst as *mut u8;
            for b in b0..b1 {
                let src = core::slice::from_raw_parts(sp.add(b * 34), 34);
                let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
                let dst = core::slice::from_raw_parts_mut(dp.add(b * 64), 64);
                for i in 0..32 {
                    let h = f32_to_f16(d * ((src[2 + i] as i8) as f32));
                    let hb = h.to_le_bytes();
                    dst[2 * i] = hb[0];
                    dst[2 * i + 1] = hb[1];
                }
            }
        }
    });
}

fn repack_q8_0_to_soa_into_par(raw: &[u8], out: &mut Vec<u8>, pool: &Dsv41CpuPool) {
    debug_assert_eq!(raw.len() % 34, 0);
    let n_blks = raw.len() / 34;
    if n_blks < 4096 {
        repack_q8_0_to_soa_into(raw, out);
        return;
    }
    out.resize(raw.len(), 0);
    const CHUNK_BLKS: usize = 2048;
    let n_chunks = (n_blks + CHUNK_BLKS - 1) / CHUNK_BLKS;
    struct Ctx {
        src: usize,
        qs_dst: usize,
        d_dst: usize,
        n_blks: usize,
    }
    let ctx = Ctx {
        src: raw.as_ptr() as usize,
        qs_dst: out.as_mut_ptr() as usize,
        d_dst: (out.as_mut_ptr() as usize) + n_blks * 32,
        n_blks,
    };
    pool.parallel_for(n_chunks, &ctx, |c, ci| {
        let b0 = ci * CHUNK_BLKS;
        let b1 = (b0 + CHUNK_BLKS).min(c.n_blks);
        // SAFETY: each chunk writes disjoint qs and d ranges within out.
        unsafe {
            let sp = c.src as *const u8;
            let qp = c.qs_dst as *mut u8;
            let dp = c.d_dst as *mut u8;
            for b in b0..b1 {
                let s = sp.add(b * 34);
                core::ptr::copy_nonoverlapping(s, dp.add(b * 2), 2);
                core::ptr::copy_nonoverlapping(s.add(2), qp.add(b * 32), 32);
            }
        }
    });
}

fn repack_q8_0_grouped_to_soa_into_par(
    raw: &[u8],
    n_groups: usize,
    out: &mut Vec<u8>,
    pool: &Dsv41CpuPool,
) {
    if raw.len() < 256 * 1024 || n_groups <= 1 {
        repack_q8_0_grouped_to_soa_into(raw, n_groups, out);
        return;
    }
    debug_assert!(raw.len() % n_groups == 0);
    let grp_bytes = raw.len() / n_groups;
    debug_assert_eq!(grp_bytes % 34, 0);
    let n_blks_g = grp_bytes / 34;
    out.resize(raw.len(), 0);
    struct Ctx {
        src: usize,
        dst: usize,
        grp_bytes: usize,
        n_blks_g: usize,
    }
    let ctx = Ctx {
        src: raw.as_ptr() as usize,
        dst: out.as_mut_ptr() as usize,
        grp_bytes,
        n_blks_g,
    };
    pool.parallel_for(n_groups, &ctx, |c, g| {
        // SAFETY: each group owns a disjoint grp_bytes span in raw and out.
        unsafe {
            let sp = (c.src as *const u8).add(g * c.grp_bytes);
            let qp = (c.dst as *mut u8).add(g * c.grp_bytes);
            let dp = qp.add(c.n_blks_g * 32);
            for b in 0..c.n_blks_g {
                let s = sp.add(b * 34);
                core::ptr::copy_nonoverlapping(s, dp.add(b * 2), 2);
                core::ptr::copy_nonoverlapping(s.add(2), qp.add(b * 32), 32);
            }
        }
    });
}

fn prefault_slice_pages_par(slice: &[u8], pool: &Dsv41CpuPool) -> u64 {
    if slice.len() < 2 * 1024 * 1024 {
        return prefault_slice_pages(slice);
    }
    madvise_willneed(slice.as_ptr(), slice.len());
    const STRIPE: usize = 4 * 1024 * 1024;
    let n_chunks = (slice.len() + STRIPE - 1) / STRIPE;
    struct Ctx {
        ptr: usize,
        len: usize,
    }
    let ctx = Ctx {
        ptr: slice.as_ptr() as usize,
        len: slice.len(),
    };
    pool.parallel_for(n_chunks, &ctx, |c, ci| {
        let start = ci * STRIPE;
        let end = (start + STRIPE).min(c.len);
        // SAFETY: slice remains live across parallel_for and read_volatile stays within [start, end).
        unsafe {
            let p = c.ptr as *const u8;
            let mut sum = 0u64;
            let mut off = start;
            while off < end {
                sum = sum.wrapping_add(core::ptr::read_volatile(p.add(off)) as u64);
                off += 4096;
            }
            if end > start {
                sum = sum.wrapping_add(core::ptr::read_volatile(p.add(end - 1)) as u64);
            }
            std::hint::black_box(sum);
        }
    });
    0
}

#[inline(never)]
fn prefault_slice_pages(slice: &[u8]) -> u64 {
    if slice.is_empty() {
        return 0;
    }
    madvise_willneed(slice.as_ptr(), slice.len());
    let mut sum = 0u64;
    let mut off = 0usize;
    while off < slice.len() {
        sum = sum.wrapping_add(unsafe { core::ptr::read_volatile(slice.as_ptr().add(off)) } as u64);
        off += 4096;
    }
    sum = sum.wrapping_add(
        unsafe { core::ptr::read_volatile(slice.as_ptr().add(slice.len() - 1)) } as u64,
    );
    std::hint::black_box(sum)
}

#[derive(Clone, Copy, Debug)]
pub struct DsparkDevTensor {
    pub buf_idx: usize,
    pub ty: GgmlType,
    pub nbytes: usize,
    pub is_q8_0_soa: bool,
}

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
    pub routed_cpu: LayerMoERef,
}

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
    pub conf_proj_host: Vec<f32>,
    pub markov_w1_ty: GgmlType,
    markov_w1_owned: Option<Vec<u8>>,
    pub layers: Vec<DsparkDeviceLayer>,
    pub mtp_kv_rings: [CudaBuffer; DSPARK_NUM_LAYERS],
    pub main_hidden_scratch: CudaBuffer,
    pub committed_seq_len: usize,
    pub total_vram_bytes: usize,
}

impl Dspark1017Model {
    pub fn load(
        ctx: &CudaContext,
        stream: &CudaStream,
        gguf_path: &Path,
    ) -> Result<Self, String> {
        Self::load_with_pruned_vocab(ctx, stream, gguf_path, None)
    }

    pub fn load_with_pruned_vocab(
        ctx: &CudaContext,
        stream: &CudaStream,
        gguf_path: &Path,
        pruned_vocab: Option<&PrunedDraftVocab>,
    ) -> Result<Self, String> {
        Self::load_with_pruned_vocab_preloaded(ctx, stream, gguf_path, pruned_vocab, None, false)
    }

    pub(crate) fn load_with_pruned_vocab_preloaded(
        ctx: &CudaContext,
        stream: &CudaStream,
        gguf_path: &Path,
        pruned_vocab: Option<&PrunedDraftVocab>,
        mut preloaded_non_moe: Option<std::collections::BTreeMap<String, Vec<u8>>>,
        markov_w1_warm: bool,
    ) -> Result<Self, String> {
        let gguf = GgufModel::open(gguf_path).map_err(|e| e.to_string())?;
        let cfg = Dspark1017Config::from_gguf(&gguf).map_err(|e| e.to_string())?;
        let manifest = DsparkGgufManifest::from_gguf(&gguf, &cfg).map_err(|e| e.to_string())?;
        if preloaded_non_moe.is_none() {
            if let Some((f, _, _)) = gguf.tensor_file_loc(&manifest.fc.name) {
                if let Ok(meta) = f.metadata() {
                    fadvise_sequential_file(f, 0, meta.len() as usize);
                }
            }
        }

        let use_q8_soa = dspark_use_q8_0_soa();
        let use_woa_f16 = dspark_use_woa_f16();
        let n_threads = Dsv41RuntimeConfig::from_env_or_default().dspark_cpu_threads;
        let load_pool = Dsv41CpuPool::global(n_threads);
        let mut pending_staging: Vec<Vec<u8>> = Vec::new();
        let mut uploaded_mmap_ranges: Vec<(*const u8, usize, String)> = Vec::new();
        let mut weight_bufs = Vec::new();
        let mut total_vram_bytes = 0usize;
        let mut upload_raw = |bytes: &[u8],
                              owned_src: Option<Vec<u8>>,
                              ty: GgmlType,
                              soa_groups: usize,
                              promote_f16: bool|
         -> Result<DsparkDevTensor, String> {
            let slice: &[u8] = owned_src.as_deref().unwrap_or(bytes);
            if promote_f16 && ty == GgmlType::Q8_0 && slice.len() % 34 == 0 {
                let mut staged = Vec::new();
                repack_q8_0_to_f16_into_par(slice, &mut staged, load_pool);
                let buf = ctx.alloc_bytes(staged.len())?;
                buf.upload_at_async_raw(0, staged.as_ptr(), staged.len(), stream)?;
                pending_staging.push(staged);
                let idx = weight_bufs.len();
                let nbytes = buf.bytes();
                total_vram_bytes += nbytes;
                weight_bufs.push(buf);
                return Ok(DsparkDevTensor {
                    buf_idx: idx,
                    ty: GgmlType::F16,
                    nbytes,
                    is_q8_0_soa: false,
                });
            }
            let can_soa = use_q8_soa && ty == GgmlType::Q8_0 && slice.len() % 34 == 0 && {
                if soa_groups <= 1 {
                    true
                } else {
                    slice.len() % soa_groups == 0
                        && (slice.len() / soa_groups) % 34 == 0
                        && (slice.len() / soa_groups) % 16 == 0
                }
            };
            let buf = ctx.alloc_bytes(slice.len())?;
            let nbytes = slice.len();
            if can_soa {
                let mut staged = Vec::new();
                if soa_groups <= 1 {
                    repack_q8_0_to_soa_into_par(slice, &mut staged, load_pool);
                } else {
                    repack_q8_0_grouped_to_soa_into_par(slice, soa_groups, &mut staged, load_pool);
                }
                buf.upload_at_async_raw(0, staged.as_ptr(), staged.len(), stream)?;
                pending_staging.push(staged);
            } else if let Some(vec_src) = owned_src {
                buf.upload_at_async_raw(0, vec_src.as_ptr(), vec_src.len(), stream)?;
                pending_staging.push(vec_src);
            } else {
                buf.upload_at_async_raw(0, slice.as_ptr(), slice.len(), stream)?;
            }
            let idx = weight_bufs.len();
            total_vram_bytes += buf.bytes();
            weight_bufs.push(buf);
            Ok(DsparkDevTensor {
                buf_idx: idx,
                ty,
                nbytes,
                is_q8_0_soa: can_soa,
            })
        };

        let conf_proj_host: Vec<f32> = if let Some(raw) = preloaded_non_moe
            .as_ref()
            .and_then(|m| m.get(&manifest.conf_proj.name))
        {
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        } else {
            let conf_raw = gguf
                .tensor_bytes(&manifest.conf_proj.name)
                .ok_or("missing conf_proj bytes")?;
            conf_raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        let mut upload = |spec: &DsparkTensorSpec,
                          soa_groups: usize,
                          promote_f16: bool|
         -> Result<DsparkDevTensor, String> {
            if let Some(owned) = preloaded_non_moe.as_mut().and_then(|m| m.remove(&spec.name)) {
                return upload_raw(&[], Some(owned), spec.ggml_type, soa_groups, promote_f16);
            }
            let bytes = gguf
                .tensor_bytes(&spec.name)
                .ok_or_else(|| format!("tensor '{}' not mmap'd in DSpark GGUF", spec.name))?;
            uploaded_mmap_ranges.push((bytes.as_ptr(), bytes.len(), spec.name.clone()));
            upload_raw(bytes, None, spec.ggml_type, soa_groups, promote_f16)
        };

        let fc = upload(&manifest.fc, 1, false)?;
        let enc_output_norm = upload(&manifest.enc_output_norm, 1, false)?;
        let output_norm = upload(&manifest.output_norm, 1, false)?;
        let conf_proj_dev = upload(&manifest.conf_proj, 1, false)?;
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
                attn_norm: upload(&lm.attn_norm, 1, false)?,
                attn_sinks: upload(&lm.attn_sinks, 1, false)?,
                wq_a: upload(&lm.wq_a, 1, false)?,
                attn_q_a_norm: upload(&lm.attn_q_a_norm, 1, false)?,
                wq_b: upload(&lm.wq_b, 1, false)?,
                wkv: upload(&lm.wkv, 1, false)?,
                attn_kv_a_norm: upload(&lm.attn_kv_a_norm, 1, false)?,
                wo_a: upload(&lm.wo_a, cfg.o_group_count, use_woa_f16)?,
                wo_b: upload(&lm.wo_b, 1, false)?,
                hc_attn_fn: upload(&lm.hc_attn_fn, 1, false)?,
                hc_attn_base: upload(&lm.hc_attn_base, 1, false)?,
                hc_attn_scale: upload(&lm.hc_attn_scale, 1, false)?,
                hc_ffn_fn: upload(&lm.hc_ffn_fn, 1, false)?,
                hc_ffn_base: upload(&lm.hc_ffn_base, 1, false)?,
                hc_ffn_scale: upload(&lm.hc_ffn_scale, 1, false)?,
                ffn_norm: upload(&lm.ffn_norm, 1, false)?,
                ffn_gate_inp: upload(&lm.ffn_gate_inp, 1, false)?,
                exp_probs_b: upload(&lm.exp_probs_b, 1, false)?,
                ffn_gate_shexp: upload(&lm.ffn_gate_shexp, 1, false)?,
                ffn_up_shexp: upload(&lm.ffn_up_shexp, 1, false)?,
                ffn_down_shexp: upload(&lm.ffn_down_shexp, 1, false)?,
                routed_cpu,
            });
        }

        let ring_bytes = cfg.sliding_window * DSV41_HEAD_DIM * 2;
        drop(upload);
        let markov_w1_owned = preloaded_non_moe
            .as_mut()
            .and_then(|m| m.remove(&manifest.markov_w1.name));
        if markov_w1_owned.is_none() {
            let mw1_bytes = gguf
                .tensor_bytes(&manifest.markov_w1.name)
                .ok_or("missing markov_w1 bytes in host RAM")?;
            if dspark_prefault_mmap() && !markov_w1_warm {
                let _ = prefault_slice_pages_par(mw1_bytes, load_pool);
            }
        }
        let markov_w2_pre = preloaded_non_moe
            .as_mut()
            .and_then(|m| m.remove(&manifest.markov_w2.name));
        let markov_w2 = if let Some(pv) = pruned_vocab {
            let row_bytes = manifest
                .markov_w2
                .ggml_type
                .nbytes(cfg.markov_rank)
                .map_err(|e| e.to_string())?;
            let pruned_bytes = if let Some(ref pre) = markov_w2_pre {
                pv.extract_pruned_rows(pre, row_bytes)?
            } else {
                let raw = gguf
                    .tensor_bytes(&manifest.markov_w2.name)
                    .ok_or_else(|| {
                        format!(
                            "tensor '{}' not mmap'd in DSpark GGUF",
                            manifest.markov_w2.name
                        )
                    })?;
                uploaded_mmap_ranges.push((raw.as_ptr(), raw.len(), manifest.markov_w2.name.clone()));
                pv.extract_pruned_rows(raw, row_bytes)?
            };
            upload_raw(&[], Some(pruned_bytes), manifest.markov_w2.ggml_type, 1, false)?
        } else if let Some(pre) = markov_w2_pre {
            upload_raw(&[], Some(pre), manifest.markov_w2.ggml_type, 1, false)?
        } else {
            let raw = gguf
                .tensor_bytes(&manifest.markov_w2.name)
                .ok_or_else(|| {
                    format!(
                        "tensor '{}' not mmap'd in DSpark GGUF",
                        manifest.markov_w2.name
                    )
                })?;
            uploaded_mmap_ranges.push((raw.as_ptr(), raw.len(), manifest.markov_w2.name.clone()));
            upload_raw(raw, None, manifest.markov_w2.ggml_type, 1, false)?
        };
        drop(upload_raw);
        drop(preloaded_non_moe);
        let mtp_kv_rings = [
            ctx.alloc_bytes(ring_bytes)?,
            ctx.alloc_bytes(ring_bytes)?,
            ctx.alloc_bytes(ring_bytes)?,
        ];
        total_vram_bytes += 3 * ring_bytes;

        let main_hidden_scratch = ctx.alloc_bytes(DSV41_MAX_SPEC_M * DSPARK_MAIN_HIDDEN_DIM * 4)?;
        total_vram_bytes += main_hidden_scratch.bytes();

        stream.synchronize()?;
        drop(pending_staging);
        for (ptr, len, name) in uploaded_mmap_ranges {
            madvise_dontneed(ptr, len);
            if let Some((f, off, nbytes)) = gguf.tensor_file_loc(&name) {
                fadvise_dontneed_file(f, off, nbytes);
            }
        }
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
            markov_w1_owned,
            layers,
            mtp_kv_rings,
            main_hidden_scratch,
            committed_seq_len: 0,
            total_vram_bytes,
        })
    }

    pub fn reset_kv(&mut self, stream: &CudaStream) -> Result<(), String> {
        self.committed_seq_len = 0;
        for r in &self.mtp_kv_rings {
            r.memset_zero_async(0, r.bytes(), stream)?;
        }
        Ok(())
    }

    pub fn lookup_markov_embed_f32(&self, token_id: i32, out: &mut [f32]) -> Result<(), String> {
        let raw = match self.markov_w1_owned.as_deref() {
            Some(v) => v,
            None => self
                .gguf
                .tensor_bytes(&self.manifest.markov_w1.name)
                .ok_or("missing markov_w1 bytes")?,
        };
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
    sign | (((e16 as u16) << 10) + ((mant >> 13) as u16) + round)
}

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

#[derive(Clone, Debug)]
pub struct LiveVerifyCostTracker {
    pub ema_ms: [f32; DSV41_MAX_SPEC_M + 1],
    pub samples: [u32; DSV41_MAX_SPEC_M + 1],
}

impl LiveVerifyCostTracker {
    pub fn new(t1_ms: f32) -> Self {
        let base = t1_ms.max(1.0);
        let mut ema_ms = [0.0f32; DSV41_MAX_SPEC_M + 1];
        let mut m = 1usize;
        while m <= DSV41_MAX_SPEC_M {
            ema_ms[m] = base * (1.0 + 0.50 * ((m - 1) as f32));
            m += 1;
        }
        Self {
            ema_ms,
            samples: [0; DSV41_MAX_SPEC_M + 1],
        }
    }

    pub fn observe_ms(&mut self, m: usize, elapsed_ms: f32) {
        if m == 0 || m > DSV41_MAX_SPEC_M || !elapsed_ms.is_finite() || elapsed_ms <= 0.1 {
            return;
        }
        let n = self.samples[m];
        if n == 0 {
            self.ema_ms[m] = elapsed_ms;
            if m == 1 {
                let mut k = 2usize;
                while k <= DSV41_MAX_SPEC_M {
                    if self.samples[k] == 0 {
                        self.ema_ms[k] = elapsed_ms * (1.0 + 0.50 * ((k - 1) as f32));
                    }
                    k += 1;
                }
            }
        } else {
            let alpha = if n < 4 { 0.35 } else { 0.15 };
            self.ema_ms[m] = (1.0 - alpha) * self.ema_ms[m] + alpha * elapsed_ms;
        }
        self.samples[m] = n.saturating_add(1);
    }

    pub fn rescale_ratios_after_t1_update(&mut self, prev_t1: f32) {
        let new_t1 = self.ema_ms[1];
        if !prev_t1.is_finite() || prev_t1 <= 0.1 || !new_t1.is_finite() || new_t1 <= 0.1 {
            return;
        }
        let scale = (new_t1 / prev_t1).clamp(0.5, 2.0);
        let mut k = 2usize;
        while k <= DSV41_MAX_SPEC_M {
            if self.samples[k] > 0 {
                let scaled = self.ema_ms[k] * scale;
                if scaled.is_finite() {
                    self.ema_ms[k] = scaled.max(new_t1);
                }
            } else {
                self.ema_ms[k] = new_t1 * (1.0 + 0.50 * ((k - 1) as f32));
            }
            k += 1;
        }
    }

    #[inline]
    pub fn cost_ms(&self, m: usize) -> f32 {
        let idx = m.clamp(1, DSV41_MAX_SPEC_M);
        self.ema_ms[idx].max(1.0)
    }

    pub fn prior_ratios_from_model(model: &VerifyCostModel) -> [f32; DSV41_MAX_SPEC_M + 1] {
        let t1 = model.cost_ms(1).max(1.0);
        let mut ratios = [1.0f32; DSV41_MAX_SPEC_M + 1];
        let mut m = 2usize;
        while m <= DSV41_MAX_SPEC_M {
            ratios[m] = (model.cost_ms(m) / t1).max(1.02);
            m += 1;
        }
        ratios
    }

    pub fn new_with_regime_priors(model: &VerifyCostModel) -> Self {
        let mut ema_ms = [0.0f32; DSV41_MAX_SPEC_M + 1];
        let mut m = 1usize;
        while m <= DSV41_MAX_SPEC_M {
            ema_ms[m] = model.cost_ms(m).max(1.0);
            m += 1;
        }
        Self {
            ema_ms,
            samples: [0; DSV41_MAX_SPEC_M + 1],
        }
    }

    pub fn observe_m1_guarded(
        &mut self,
        elapsed_ms: f32,
        prior_ratios: &[f32; DSV41_MAX_SPEC_M + 1],
    ) {
        if !elapsed_ms.is_finite() || elapsed_ms <= 0.1 {
            return;
        }
        let n = self.samples[1];
        let prev_t1 = self.ema_ms[1].max(1.0);
        if n == 0 {
            let clamped = elapsed_ms.clamp(5.0, 250.0);
            self.ema_ms[1] = clamped;
            let mut k = 2usize;
            while k <= DSV41_MAX_SPEC_M {
                if self.samples[k] == 0 {
                    self.ema_ms[k] = clamped * prior_ratios[k].max(1.02);
                }
                k += 1;
            }
        } else {
            let clamped = elapsed_ms.clamp(prev_t1 * 0.50, prev_t1 * 1.80);
            let alpha = if n < 4 { 0.25 } else { 0.15 };
            let new_t1 = ((1.0 - alpha) * prev_t1 + alpha * clamped).max(1.0);
            self.ema_ms[1] = new_t1;
            let scale = (new_t1 / prev_t1).clamp(0.5, 2.0);
            let mut k = 2usize;
            while k <= DSV41_MAX_SPEC_M {
                if self.samples[k] > 0 {
                    let scaled = self.ema_ms[k] * scale;
                    if scaled.is_finite() {
                        self.ema_ms[k] = scaled.max(new_t1 * 1.02);
                    }
                } else {
                    self.ema_ms[k] = new_t1 * prior_ratios[k].max(1.02);
                }
                k += 1;
            }
        }
        self.samples[1] = n.saturating_add(1);
    }

    pub fn observe_verify_guarded(
        &mut self,
        m: usize,
        elapsed_ms: f32,
        prior_ratios: &[f32; DSV41_MAX_SPEC_M + 1],
    ) {
        if m < 2 || m > DSV41_MAX_SPEC_M || !elapsed_ms.is_finite() || elapsed_ms <= 0.1 {
            return;
        }
        let t1 = self.cost_ms(1);
        let prior = t1 * prior_ratios[m].max(1.02);
        let obs = elapsed_ms.clamp(t1 * 1.02, prior * 1.35);
        let n = self.samples[m];
        if n == 0 {
            self.ema_ms[m] = 0.50 * prior + 0.50 * obs;
        } else {
            let alpha = if n < 4 { 0.30 } else { 0.15 };
            self.ema_ms[m] = (1.0 - alpha) * self.ema_ms[m] + alpha * obs;
        }
        self.samples[m] = n.saturating_add(1);
    }
}

#[derive(Clone, Debug)]
pub struct DsparkConfidenceScheduler {
    pub cost_model: VerifyCostModel,
    pub draft_ms: f32,
    pub min_speedup: f32,
    pub p_min_early_stop: f32,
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
            draft_ms: 5.0,
            min_speedup: 1.02,
            p_min_early_stop: 0.30,
            conf_calib: 1.0,
        }
    }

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
        let new_surv = prev_survival * c;
        let rem_steps = DSPARK_BLOCK_SIZE - step_idx;
        let opt_expected_gain = new_surv * (rem_steps as f32);
        opt_expected_gain >= 0.15
    }

    pub fn select_optimal_k(&self, raw_confs: &[f32]) -> (usize, f32) {
        let n = raw_confs.len().min(DSPARK_BLOCK_SIZE);
        if n == 0 {
            return (0, 1.0);
        }
        let mut cal = [0.0f32; DSPARK_BLOCK_SIZE];
        for i in 0..n {
            cal[i] = (raw_confs[i] * self.conf_calib).clamp(0.0, 1.0);
        }
        self.cost_model
            .optimal_k(&cal[..n], self.draft_ms, self.min_speedup)
    }

    pub fn select_post_draft_k(&self, raw_confs: &[f32]) -> (usize, f32) {
        let n = raw_confs.len().min(DSPARK_BLOCK_SIZE);
        if n == 0 {
            return (0, 1.0);
        }
        let mut cal = [0.0f32; DSPARK_BLOCK_SIZE];
        for i in 0..n {
            cal[i] = (raw_confs[i] * self.conf_calib).clamp(0.0, 1.0);
        }
        let t1 = self.cost_model.cost_ms(1);
        let draft_ms = self.draft_ms.max(0.0);
        let mut best_k = 0usize;
        let mut best_amort_tps = 0.0f32;
        let mut best_sunk_sp = 1.0f32;
        let mut expected = 1.0f32;
        let mut survival = 1.0f32;
        for k in 1..=n {
            survival *= cal[k - 1];
            expected += survival;
            let v_ms = self.cost_model.cost_ms(k + 1);
            let sunk_sp = (expected / v_ms) * t1;
            if sunk_sp >= 1.0 {
                let amort_tps = expected / (draft_ms + v_ms);
                if amort_tps > best_amort_tps {
                    best_amort_tps = amort_tps;
                    best_k = k;
                    best_sunk_sp = sunk_sp;
                }
            }
        }
        if best_k > 0 {
            (best_k, best_sunk_sp)
        } else if n >= 2 && cal[0] >= 0.65 && cal[1] >= 0.55 {
            let exp = 1.0 + cal[0] + cal[0] * cal[1];
            (2, exp * t1 / self.cost_model.cost_ms(3))
        } else if cal[0] >= 0.55 {
            (1, (1.0 + cal[0]) * t1 / self.cost_model.cost_ms(2))
        } else {
            (0, 1.0)
        }
    }

    pub fn select_live_post_draft_k(
        &self,
        raw_confs: &[f32],
        live_costs: &LiveVerifyCostTracker,
    ) -> (usize, f32) {
        let n = raw_confs.len().min(DSPARK_BLOCK_SIZE);
        if n == 0 {
            return (0, 1.0);
        }
        let mut cal = [0.0f32; DSPARK_BLOCK_SIZE];
        for i in 0..n {
            cal[i] = (raw_confs[i] * self.conf_calib).clamp(0.0, 1.0);
        }
        let t1 = live_costs.cost_ms(1);
        let draft_ms = self.draft_ms.max(0.0);
        let mut best_k = 0usize;
        let mut best_amort_tps = 0.0f32;
        let mut best_sunk_sp = 1.0f32;
        let mut expected = 1.0f32;
        let mut survival = 1.0f32;
        for k in 1..=n {
            survival *= cal[k - 1];
            expected += survival;
            let v_ms = live_costs.cost_ms(k + 1);
            let sunk_sp = (expected / v_ms) * t1;
            if sunk_sp >= 1.02 {
                let amort_tps = expected / (draft_ms + v_ms);
                if amort_tps > best_amort_tps {
                    best_amort_tps = amort_tps;
                    best_k = k;
                    best_sunk_sp = sunk_sp;
                }
            }
        }
        if best_k > 0 {
            (best_k, best_sunk_sp)
        } else {
            (0, 1.0)
        }
    }

    pub fn can_reach_live_roi_from_step0(
        &self,
        raw_conf0: f32,
        max_k: usize,
        live_costs: &LiveVerifyCostTracker,
    ) -> bool {
        let c0 = (raw_conf0 * self.conf_calib).clamp(0.0, 1.0);
        let t1 = live_costs.cost_ms(1);
        let lim = max_k.min(DSPARK_BLOCK_SIZE);
        for k in 1..=lim {
            let opt_expected = 1.0 + c0 * (k as f32);
            let v_ms = live_costs.cost_ms(k + 1);
            if (opt_expected / v_ms) * t1 >= 1.02 {
                return true;
            }
        }
        false
    }

    pub fn observe_draft_ms(&mut self, draft_elapsed_ms: f32) {
        if draft_elapsed_ms.is_finite() && draft_elapsed_ms > 0.0 {
            let clamped = draft_elapsed_ms.clamp(1.5, 25.0);
            self.draft_ms = (0.85 * self.draft_ms + 0.15 * clamped).clamp(1.5, 25.0);
        }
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

#[derive(Clone, Debug)]
pub struct TargetEntropyGate {
    pub high_entropy_nats: f32,
    pub wake_entropy_nats: f32,
    pub wake_streak_required: usize,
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

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_cached() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn argmax_f32_avx2(slice: &[f32]) -> usize {
    use core::arch::x86_64::*;
    let n = slice.len();
    let ptr = slice.as_ptr();
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    let mut best_vec = _mm256_set1_ps(best_v);
    let mut i = 0usize;
    while i + 32 <= n {
        let v0 = _mm256_loadu_ps(ptr.add(i));
        let v1 = _mm256_loadu_ps(ptr.add(i + 8));
        let v2 = _mm256_loadu_ps(ptr.add(i + 16));
        let v3 = _mm256_loadu_ps(ptr.add(i + 24));
        let m01 = _mm256_max_ps(v0, v1);
        let m23 = _mm256_max_ps(v2, v3);
        let m = _mm256_max_ps(m01, m23);
        let cmp = _mm256_cmp_ps(m, best_vec, _CMP_GT_OQ);
        if _mm256_movemask_ps(cmp) != 0 {
            for k in 0..32 {
                let v = *ptr.add(i + k);
                if v > best_v {
                    best_v = v;
                    best_i = i + k;
                }
            }
            best_vec = _mm256_set1_ps(best_v);
        }
        i += 32;
    }
    while i < n {
        let v = *ptr.add(i);
        if v > best_v {
            best_v = v;
            best_i = i;
        }
        i += 1;
    }
    best_i
}

#[inline]
pub fn argmax_f32_fast(slice: &[f32]) -> usize {
    if slice.is_empty() {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    if slice.len() >= 64 && has_avx2_cached() {
        return unsafe { argmax_f32_avx2(slice) };
    }
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn logits_entropy_nats_avx2(logits: &[f32], inv_t: f32) -> f32 {
    use core::arch::x86_64::*;
    let n = logits.len();
    let ptr = logits.as_ptr();
    let mut m0 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut m1 = m0;
    let mut m2 = m0;
    let mut m3 = m0;
    let mut i = 0usize;
    while i + 32 <= n {
        m0 = _mm256_max_ps(m0, _mm256_loadu_ps(ptr.add(i)));
        m1 = _mm256_max_ps(m1, _mm256_loadu_ps(ptr.add(i + 8)));
        m2 = _mm256_max_ps(m2, _mm256_loadu_ps(ptr.add(i + 16)));
        m3 = _mm256_max_ps(m3, _mm256_loadu_ps(ptr.add(i + 24)));
        i += 32;
    }
    let m01 = _mm256_max_ps(m0, m1);
    let m23 = _mm256_max_ps(m2, m3);
    let m_all = _mm256_max_ps(m01, m23);
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), m_all);
    let mut max_l = tmp[0];
    for &v in &tmp[1..] {
        if v > max_l {
            max_l = v;
        }
    }
    while i < n {
        let v = *ptr.add(i);
        if v > max_l {
            max_l = v;
        }
        i += 1;
    }
    if !max_l.is_finite() {
        return 0.0;
    }

    let cutoff = max_l - 16.0 / inv_t;
    let cut_v = _mm256_set1_ps(cutoff);
    let mut z = 0.0f64;
    let mut weighted_x = 0.0f64;
    let mut j = 0usize;
    while j + 32 <= n {
        let v0 = _mm256_loadu_ps(ptr.add(j));
        let v1 = _mm256_loadu_ps(ptr.add(j + 8));
        let v2 = _mm256_loadu_ps(ptr.add(j + 16));
        let v3 = _mm256_loadu_ps(ptr.add(j + 24));
        let b0 = _mm256_movemask_ps(_mm256_cmp_ps(v0, cut_v, _CMP_GE_OQ));
        let b1 = _mm256_movemask_ps(_mm256_cmp_ps(v1, cut_v, _CMP_GE_OQ));
        let b2 = _mm256_movemask_ps(_mm256_cmp_ps(v2, cut_v, _CMP_GE_OQ));
        let b3 = _mm256_movemask_ps(_mm256_cmp_ps(v3, cut_v, _CMP_GE_OQ));
        let any = b0 | b1 | b2 | b3;
        if any != 0 {
            let mut msk = (b0 as u32)
                | ((b1 as u32) << 8)
                | ((b2 as u32) << 16)
                | ((b3 as u32) << 24);
            while msk != 0 {
                let bit = msk.trailing_zeros() as usize;
                msk &= msk - 1;
                let v = *ptr.add(j + bit);
                let x = ((v - max_l) * inv_t) as f64;
                let e = x.exp();
                z += e;
                weighted_x += e * x;
            }
        }
        j += 32;
    }
    while j < n {
        let v = *ptr.add(j);
        if v >= cutoff {
            let x = ((v - max_l) * inv_t) as f64;
            let e = x.exp();
            z += e;
            weighted_x += e * x;
        }
        j += 1;
    }
    if z <= 0.0 {
        return 0.0;
    }
    (z.ln() - weighted_x / z).max(0.0) as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn collect_above_cutoff_avx2(logits: &[f32], inv_t: f32, out: &mut Vec<(usize, f32)>) -> bool {
    use core::arch::x86_64::*;
    let n = logits.len();
    let ptr = logits.as_ptr();
    let mut m0 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut m1 = m0;
    let mut m2 = m0;
    let mut m3 = m0;
    let mut i = 0usize;
    while i + 32 <= n {
        m0 = _mm256_max_ps(m0, _mm256_loadu_ps(ptr.add(i)));
        m1 = _mm256_max_ps(m1, _mm256_loadu_ps(ptr.add(i + 8)));
        m2 = _mm256_max_ps(m2, _mm256_loadu_ps(ptr.add(i + 16)));
        m3 = _mm256_max_ps(m3, _mm256_loadu_ps(ptr.add(i + 24)));
        i += 32;
    }
    let m_all = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), m_all);
    let mut max_l = tmp[0];
    for &v in &tmp[1..] {
        if v > max_l {
            max_l = v;
        }
    }
    while i < n {
        let v = *ptr.add(i);
        if v > max_l {
            max_l = v;
        }
        i += 1;
    }
    if !max_l.is_finite() {
        return false;
    }
    let cutoff = max_l - 20.0 / inv_t;
    let cut_v = _mm256_set1_ps(cutoff);
    let mut j = 0usize;
    while j + 32 <= n {
        let v0 = _mm256_loadu_ps(ptr.add(j));
        let v1 = _mm256_loadu_ps(ptr.add(j + 8));
        let v2 = _mm256_loadu_ps(ptr.add(j + 16));
        let v3 = _mm256_loadu_ps(ptr.add(j + 24));
        let b0 = _mm256_movemask_ps(_mm256_cmp_ps(v0, cut_v, _CMP_GE_OQ));
        let b1 = _mm256_movemask_ps(_mm256_cmp_ps(v1, cut_v, _CMP_GE_OQ));
        let b2 = _mm256_movemask_ps(_mm256_cmp_ps(v2, cut_v, _CMP_GE_OQ));
        let b3 = _mm256_movemask_ps(_mm256_cmp_ps(v3, cut_v, _CMP_GE_OQ));
        let any = b0 | b1 | b2 | b3;
        if any != 0 {
            let mut msk = (b0 as u32)
                | ((b1 as u32) << 8)
                | ((b2 as u32) << 16)
                | ((b3 as u32) << 24);
            while msk != 0 {
                let bit = msk.trailing_zeros() as usize;
                msk &= msk - 1;
                let idx = j + bit;
                out.push((idx, *ptr.add(idx)));
            }
        }
        j += 32;
    }
    while j < n {
        let v = *ptr.add(j);
        if v >= cutoff {
            out.push((j, v));
        }
        j += 1;
    }
    true
}

fn select_top_k_logits(
    logits: &[f32],
    k_keep: usize,
    inv_t: f32,
    strict_k: bool,
) -> Vec<(usize, f32)> {
    let mut pairs: Vec<(usize, f32)> = if logits.len() >= 1024 && k_keep < logits.len() {
        let mut filtered = Vec::with_capacity(k_keep.saturating_mul(4).min(512));
        let ok = {
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2_cached() {
                    // SAFETY: has_avx2_cached() verifies AVX2 support and logits bounds are checked.
                    unsafe { collect_above_cutoff_avx2(logits, inv_t, &mut filtered) }
                } else {
                    false
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let mut max_l = f32::NEG_INFINITY;
                for &v in logits {
                    if v > max_l {
                        max_l = v;
                    }
                }
                if max_l.is_finite() {
                    let cutoff = max_l - 20.0 / inv_t;
                    for (idx, &v) in logits.iter().enumerate() {
                        if v >= cutoff {
                            filtered.push((idx, v));
                        }
                    }
                    true
                } else {
                    false
                }
            }
        };
        if ok && !filtered.is_empty() && (!strict_k || filtered.len() >= k_keep) {
            filtered
        } else {
            logits.iter().copied().enumerate().collect()
        }
    } else {
        logits.iter().copied().enumerate().collect()
    };
    if k_keep < pairs.len() {
        pairs.select_nth_unstable_by(k_keep - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        pairs.truncate(k_keep);
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs
}

impl TargetEntropyGate {
    pub fn logits_entropy_nats(logits: &[f32], temperature: f32) -> f32 {
        if logits.len() <= 1 {
            return 0.0;
        }
        let inv_t = if temperature > 1e-4 {
            1.0f32 / temperature
        } else {
            1.0f32
        };
        #[cfg(target_arch = "x86_64")]
        if logits.len() >= 64 && has_avx2_cached() {
            return unsafe { logits_entropy_nats_avx2(logits, inv_t) };
        }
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
        (z.ln() - weighted_x / z).max(0.0) as f32
    }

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

    pub fn trigger_low_roi_cooldown(&mut self) {
        let mult = 1usize << self.consecutive_triggers.min(3);
        self.cooldown_remaining = (self.base_cooldown_steps * mult).min(self.max_cooldown_steps);
        self.consecutive_triggers = self.consecutive_triggers.saturating_add(1);
        self.low_entropy_streak = 0;
    }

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

#[derive(Clone, Debug)]
pub struct PrunedDraftVocab {
    pub full_vocab_size: usize,
    pub active_to_full: Vec<u32>,
    pub full_to_active: Vec<i32>,
}

impl PrunedDraftVocab {
    pub fn build(
        full_vocab_size: usize,
        pruned_size: usize,
        pinned_ids: &[u32],
        token_scores: Option<&[f32]>,
    ) -> Self {
        let cap = pruned_size.min(full_vocab_size);
        let mut full_to_active = vec![-1i32; full_vocab_size];
        let mut active_to_full = Vec::with_capacity(cap);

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
            return (self.to_full_id(argmax_f32_fast(pruned_logits)), Vec::new());
        }

        let inv_t = 1.0f32 / temperature.max(1e-5);
        let k_keep = if top_k > 0 {
            top_k.min(top_n_qdist.max(1)).min(pruned_logits.len())
        } else {
            top_n_qdist.max(1).min(pruned_logits.len())
        };
        let pairs = select_top_k_logits(pruned_logits, k_keep, inv_t, top_k > 0);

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

#[derive(Clone, Debug)]
pub enum CascadeDecision {
    UseSuffix(SuffixDraftPlan),
    RunDspark,
    SkipToBaseline,
}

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

pub const BLOCK_Q2_K_BYTES: usize = 84;
const BLOCK_Q8_1_BYTES: usize = 40;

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
const Q2K_SHUF_SC01: [u8; 64] = [
    0, 0x80, 0, 0x80, 0, 0x80, 0, 0x80, 4, 0x80, 4, 0x80, 4, 0x80, 4, 0x80,
    1, 0x80, 1, 0x80, 1, 0x80, 1, 0x80, 5, 0x80, 5, 0x80, 5, 0x80, 5, 0x80,
    2, 0x80, 2, 0x80, 2, 0x80, 2, 0x80, 6, 0x80, 6, 0x80, 6, 0x80, 6, 0x80,
    3, 0x80, 3, 0x80, 3, 0x80, 3, 0x80, 7, 0x80, 7, 0x80, 7, 0x80, 7, 0x80,
];

#[cfg(target_arch = "x86_64")]
const Q2K_SHUF_SC23: [u8; 64] = [
    8, 0x80, 8, 0x80, 8, 0x80, 8, 0x80, 12, 0x80, 12, 0x80, 12, 0x80, 12, 0x80,
    9, 0x80, 9, 0x80, 9, 0x80, 9, 0x80, 13, 0x80, 13, 0x80, 13, 0x80, 13, 0x80,
    10, 0x80, 10, 0x80, 10, 0x80, 10, 0x80, 14, 0x80, 14, 0x80, 14, 0x80, 14, 0x80,
    11, 0x80, 11, 0x80, 11, 0x80, 11, 0x80, 15, 0x80, 15, 0x80, 15, 0x80, 15, 0x80,
];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn dot_q2_k_q8_k_mt_avx512vnni(raw_w: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
    use core::arch::x86_64::*;
    let m = ys.len();
    let nb = ys[0].len();
    let mask3_256 = _mm256_set1_epi8(3);
    let mask_lo4 = _mm_set1_epi8(0x0F);
    let shuf_sc01 = _mm512_loadu_si512(Q2K_SHUF_SC01.as_ptr() as *const _);
    let shuf_sc23 = _mm512_loadu_si512(Q2K_SHUF_SC23.as_ptr() as *const _);
    let zero = _mm512_setzero_si512();

    let mut acc = [0.0f32; 8];
    let base_ptr = raw_w.as_ptr();
    for b in 0..nb {
        let blk = base_ptr.add(b * BLOCK_Q2_K_BYTES);
        if b + 2 < nb {
            _mm_prefetch(base_ptr.add((b + 2) * BLOCK_Q2_K_BYTES) as *const i8, _MM_HINT_T0);
        }
        let sc_bytes = _mm_loadu_si128(blk as *const __m128i);
        let dm_raw = (blk.add(80) as *const u32).read_unaligned();
        let dm_f32 = _mm_cvtph_ps(_mm_cvtsi32_si128(dm_raw as i32));
        let dm_neg = _mm_mul_ps(dm_f32, _mm_setr_ps(1.0, -1.0, 0.0, 0.0));

        let sc_lo = _mm_and_si128(sc_bytes, mask_lo4);
        let sc_hi = _mm_and_si128(_mm_srli_epi16(sc_bytes, 4), mask_lo4);
        let mins_i16 = _mm256_cvtepu8_epi16(sc_hi);
        let sc_bcast = _mm512_broadcast_i32x4(sc_lo);
        let sc01 = _mm512_shuffle_epi8(sc_bcast, shuf_sc01);
        let sc23 = _mm512_shuffle_epi8(sc_bcast, shuf_sc23);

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

        for t in 0..m {
            let yb = ys[t].get_unchecked(b);
            let yptr = yb.qs.as_ptr();
            let dp0 = _mm512_dpbusd_epi32(zero, u01, _mm512_loadu_si512(yptr as *const _));
            let dp1 = _mm512_dpbusd_epi32(zero, u23, _mm512_loadu_si512(yptr.add(64) as *const _));
            let dp2 = _mm512_dpbusd_epi32(zero, u45, _mm512_loadu_si512(yptr.add(128) as *const _));
            let dp3 = _mm512_dpbusd_epi32(zero, u67, _mm512_loadu_si512(yptr.add(192) as *const _));

            let p01 = _mm512_packs_epi32(dp0, dp1);
            let p23 = _mm512_packs_epi32(dp2, dp3);
            let sv = _mm512_add_epi32(_mm512_madd_epi16(p01, sc01), _mm512_madd_epi16(p23, sc23));
            let sv_y = _mm256_add_epi32(_mm512_castsi512_si256(sv), _mm512_extracti64x4_epi64(sv, 1));
            let sv_x = _mm_add_epi32(_mm256_castsi256_si128(sv_y), _mm256_extracti128_si256(sv_y, 1));

            let bs = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
            let mv_y = _mm256_madd_epi16(mins_i16, bs);
            let mv_x = _mm_add_epi32(_mm256_castsi256_si128(mv_y), _mm256_extracti128_si256(mv_y, 1));

            let h = _mm_hadd_epi32(sv_x, mv_x);
            let h2 = _mm_hadd_epi32(h, h);
            let prod = _mm_mul_ps(_mm_cvtepi32_ps(h2), dm_neg);
            let term = _mm_cvtss_f32(_mm_add_ss(prod, _mm_movehdup_ps(prod)));
            acc[t] += yb.d * term;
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
        static FLAG: OnceLock<bool> = OnceLock::new();
        *FLAG.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512vnni")
                && std::arch::is_x86_feature_detected!("f16c")
                && std::arch::is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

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

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct BlockQ2KR4 {
    pub q2: [[u8; 64]; 4],
    pub scales: [[u8; 16]; 4],
    pub d: [u16; 4],
    pub dmin: [u16; 4],
}

impl Default for BlockQ2KR4 {
    #[inline]
    fn default() -> Self {
        Self {
            q2: [[0u8; 64]; 4],
            scales: [[0u8; 16]; 4],
            d: [0u16; 4],
            dmin: [0u16; 4],
        }
    }
}

const _: () = assert!(core::mem::size_of::<BlockQ2KR4>() == 336);

#[inline]
pub const fn q2_k_r4_matrix_bytes(nrows: usize, nb: usize) -> usize {
    r4_n_groups(nrows) * nb * core::mem::size_of::<BlockQ2KR4>()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn repack_q2_k_r4_range_avx2(
    raw_ptr: *const u8,
    nrows: usize,
    nb: usize,
    dst: *mut BlockQ2KR4,
    rg_start: usize,
    rg_end: usize,
) {
    use core::arch::x86_64::*;
    let row_bytes = nb * BLOCK_Q2_K_BYTES;
    let m03 = _mm256_set1_epi8(0x03u8 as i8);
    let m0c = _mm256_set1_epi8(0x0Cu8 as i8);
    let m30 = _mm256_set1_epi8(0x30u8 as i8);
    let mc0 = _mm256_set1_epi8(0xC0u8 as i8);
    let zero256 = _mm256_setzero_si256();
    let zero128 = _mm_setzero_si128();

    for rg in rg_start..rg_end {
        let r_base = rg * 4;
        let valid_k = nrows.saturating_sub(r_base).min(4);
        let group_dst = dst.add(rg * nb);
        for i in 0..nb {
            let blk = group_dst.add(i);
            let q2_ptr = core::ptr::addr_of_mut!((*blk).q2) as *mut [u8; 64];
            let sc_ptr = core::ptr::addr_of_mut!((*blk).scales) as *mut [u8; 16];
            let d_ptr = core::ptr::addr_of_mut!((*blk).d) as *mut u16;
            let dm_ptr = core::ptr::addr_of_mut!((*blk).dmin) as *mut u16;
            for k in 0..valid_k {
                let p = raw_ptr.add((r_base + k) * row_bytes + i * BLOCK_Q2_K_BYTES);
                if i + 4 < nb {
                    _mm_prefetch(p.add(4 * BLOCK_Q2_K_BYTES) as *const i8, _MM_HINT_T0);
                }
                let sc = _mm_loadu_si128(p as *const __m128i);
                _mm_storeu_si128(sc_ptr.add(k) as *mut __m128i, sc);
                let qs = p.add(16);
                let va = _mm256_loadu_si256(qs as *const __m256i);
                let vc = _mm256_loadu_si256(qs.add(32) as *const __m256i);
                let va_s2 = _mm256_srli_epi16(va, 2);
                let va_s4 = _mm256_srli_epi16(va, 4);
                let vc_l2 = _mm256_slli_epi16(vc, 2);
                let vc_l4 = _mm256_slli_epi16(vc, 4);
                let lo = _mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(va, m03), _mm256_and_si256(va_s2, m0c)),
                    _mm256_or_si256(_mm256_and_si256(vc_l4, m30), _mm256_and_si256(vc_l2, mc0)),
                );
                let hi = _mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(va_s2, m03), _mm256_and_si256(va_s4, m0c)),
                    _mm256_or_si256(_mm256_and_si256(vc_l2, m30), _mm256_and_si256(vc, mc0)),
                );
                let qdst = q2_ptr.add(k) as *mut u8;
                _mm256_storeu_si256(qdst as *mut __m256i, lo);
                _mm256_storeu_si256(qdst.add(32) as *mut __m256i, hi);
                *d_ptr.add(k) = (p.add(80) as *const u16).read_unaligned();
                *dm_ptr.add(k) = (p.add(82) as *const u16).read_unaligned();
            }
            for k in valid_k..4 {
                let qdst = q2_ptr.add(k) as *mut u8;
                _mm256_storeu_si256(qdst as *mut __m256i, zero256);
                _mm256_storeu_si256(qdst.add(32) as *mut __m256i, zero256);
                _mm_storeu_si128(sc_ptr.add(k) as *mut __m128i, zero128);
                *d_ptr.add(k) = 0;
                *dm_ptr.add(k) = 0;
            }
        }
    }
}

pub unsafe fn repack_q2_k_r4_range(
    raw: &[u8],
    nrows: usize,
    nb: usize,
    dst: *mut BlockQ2KR4,
    rg_start: usize,
    rg_end: usize,
) {
    let row_bytes = nb * BLOCK_Q2_K_BYTES;
    debug_assert!(raw.len() >= nrows * row_bytes);
    let raw_ptr = raw.as_ptr();

    #[cfg(target_arch = "x86_64")]
    if has_avx2_cached() {
        repack_q2_k_r4_range_avx2(raw_ptr, nrows, nb, dst, rg_start, rg_end);
        return;
    }

    for rg in rg_start..rg_end {
        let r_base = rg * 4;
        let valid_k = nrows.saturating_sub(r_base).min(4);
        let group_dst = dst.add(rg * nb);
        for i in 0..nb {
            let mut b = BlockQ2KR4::default();
            for k in 0..valid_k {
                let p = raw_ptr.add((r_base + k) * row_bytes + i * BLOCK_Q2_K_BYTES);
                core::ptr::copy_nonoverlapping(p, b.scales[k].as_mut_ptr(), 16);
                let qs = p.add(16);
                for l in 0..32 {
                    let a = *qs.add(l);
                    let c = *qs.add(32 + l);
                    b.q2[k][l] =
                        (a & 0x03) | ((a & 0x30) >> 2) | ((c & 0x03) << 4) | ((c & 0x30) << 2);
                    b.q2[k][32 + l] =
                        ((a & 0x0C) >> 2) | ((a & 0xC0) >> 4) | ((c & 0x0C) << 2) | (c & 0xC0);
                }
                b.d[k] = (p.add(80) as *const u16).read_unaligned();
                b.dmin[k] = (p.add(82) as *const u16).read_unaligned();
            }
            group_dst.add(i).write(b);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn matmul_q2_k_r4_scalar(
    r4_ptr: *const BlockQ2KR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    m: usize,
    out_local: *mut f32,
    out_stride: usize,
) {
    if r0 >= r1 || m == 0 {
        return;
    }
    let rg_start = r0 >> 2;
    let rg_end = (r1 + 3) >> 2;
    for rg in rg_start..rg_end {
        let r_base = rg << 2;
        let grp = r4_ptr.add(rg * nb);
        for k in 0..4 {
            let r = r_base + k;
            if r < r0 || r >= r1 {
                continue;
            }
            let mut acc = [0.0f32; 8];
            let mut acc_dyn = if m > 8 { vec![0.0f32; m] } else { Vec::new() };
            let acc_sl: &mut [f32] = if m <= 8 { &mut acc[..m] } else { &mut acc_dyn[..m] };
            for i in 0..nb {
                let blk = &*grp.add(i);
                let d = f16_to_f32(blk.d[k]);
                let dmin = f16_to_f32(blk.dmin[k]);
                let scales = &blk.scales[k];
                let q2 = &blk.q2[k];

                let mut w_unpacked = [0u8; QK_K];
                for q in 0..4 {
                    let sh = q * 2;
                    let base = q * 64;
                    for j in 0..64 {
                        w_unpacked[base + j] = (q2[j] >> sh) & 3;
                    }
                }
                for t in 0..m {
                    let yb = &*y_packed.add(i * m + t);
                    let mut isum = 0i32;
                    let mut summs = 0i32;
                    for is in 0..16 {
                        let sc = (scales[is] & 0x0F) as i32;
                        let mn = (scales[is] >> 4) as i32;
                        summs += mn * (yb.bsums[is] as i32);
                        let base = is * 16;
                        let mut sub = 0i32;
                        for l in 0..16 {
                            sub += (w_unpacked[base + l] as i32) * (yb.qs[base + l] as i32);
                        }
                        isum += sc * sub;
                    }
                    acc_sl[t] += yb.d * (d * (isum as f32) - dmin * (summs as f32));
                }
            }
            let local_r = r - r0;
            for t in 0..m {
                *out_local.add(t * out_stride + local_r) = acc_sl[t];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod q2k_r4_avx512 {
    use super::{BlockQ2KR4, Q2K_SHUF_SC01, Q2K_SHUF_SC23};
    use crate::quants::BlockQ8K;
    use core::arch::x86_64::*;

    #[repr(align(64))]
    struct Align64([u8; 64]);

    static LANE_OFF_LUT4: Align64 = Align64([
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
        8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
        12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    ]);

    #[inline(always)]
    unsafe fn hsum1_ymm_i32(v: __m256i) -> i32 {
        let x = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0x4E));
        let x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0xB1));
        _mm_cvtsi128_si32(x)
    }

    #[inline(always)]
    unsafe fn hsum4_ymm_i32(v0: __m256i, v1: __m256i, v2: __m256i, v3: __m256i) -> __m128i {
        let t0 = _mm256_unpacklo_epi32(v0, v1);
        let t1 = _mm256_unpackhi_epi32(v0, v1);
        let t2 = _mm256_unpacklo_epi32(v2, v3);
        let t3 = _mm256_unpackhi_epi32(v2, v3);
        let s01 = _mm256_add_epi32(t0, t1);
        let s23 = _mm256_add_epi32(t2, t3);
        let lo = _mm256_unpacklo_epi64(s01, s23);
        let hi = _mm256_unpackhi_epi64(s01, s23);
        let y = _mm256_add_epi32(lo, hi);
        _mm_add_epi32(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1))
    }

    #[inline(always)]
    unsafe fn fold512_to_256(v: __m512i) -> __m256i {
        _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1))
    }

    #[inline(always)]
    unsafe fn hsum4_zmm_i32(v0: __m512i, v1: __m512i, v2: __m512i, v3: __m512i) -> __m128i {
        hsum4_ymm_i32(
            fold512_to_256(v0),
            fold512_to_256(v1),
            fold512_to_256(v2),
            fold512_to_256(v3),
        )
    }

    #[inline(always)]
    unsafe fn transpose4_ps(r0: __m128, r1: __m128, r2: __m128, r3: __m128) -> (__m128, __m128, __m128, __m128) {
        let t0 = _mm_unpacklo_ps(r0, r1);
        let t1 = _mm_unpacklo_ps(r2, r3);
        let t2 = _mm_unpackhi_ps(r0, r1);
        let t3 = _mm_unpackhi_ps(r2, r3);
        (
            _mm_movelh_ps(t0, t1),
            _mm_movehl_ps(t1, t0),
            _mm_movelh_ps(t2, t3),
            _mm_movehl_ps(t3, t2),
        )
    }

    #[inline(always)]
    unsafe fn store_group4(
        vals: __m128,
        r_base: usize,
        r0: usize,
        r1: usize,
        dst_tok: *mut f32,
    ) {
        if r_base >= r0 && r_base + 4 <= r1 {
            _mm_storeu_ps(dst_tok.add(r_base - r0), vals);
        } else {
            let mut tmp = [0.0f32; 4];
            _mm_storeu_ps(tmp.as_mut_ptr(), vals);
            for k in 0..4 {
                let r = r_base + k;
                if r >= r0 && r < r1 {
                    *dst_tok.add(r - r0) = tmp[k];
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn prefetch_q2k_r4_next_dist<const DIST: usize>(
        grp: *const BlockQ2KR4,
        end_ptr: *const BlockQ2KR4,
        i: usize,
    ) {
        let pf = grp.add(i + DIST);
        if pf < end_ptr {
            let p = pf as *const i8;
            _mm_prefetch(p, _MM_HINT_T0);
            _mm_prefetch(p.add(64), _MM_HINT_T0);
            _mm_prefetch(p.add(128), _MM_HINT_T0);
            _mm_prefetch(p.add(192), _MM_HINT_T0);
            _mm_prefetch(p.add(256), _MM_HINT_T0);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
    pub unsafe fn matmul_q2_k_r4_m1(
        r4_ptr: *const BlockQ2KR4,
        nb: usize,
        r0: usize,
        r1: usize,
        y: *const BlockQ8K,
        out_local: *mut f32,
    ) {
        let mask3 = _mm512_set1_epi8(3);
        let shuf_sc01 = _mm512_loadu_si512(Q2K_SHUF_SC01.as_ptr() as *const _);
        let shuf_sc23 = _mm512_loadu_si512(Q2K_SHUF_SC23.as_ptr() as *const _);
        let mask_lo4 = _mm_set1_epi8(0x0F);
        let zero = _mm512_setzero_si512();

        let rg_start = r0 >> 2;
        let rg_end = (r1 + 3) >> 2;
        let end_ptr = r4_ptr.add(rg_end * nb);
        for rg in rg_start..rg_end {
            let grp = r4_ptr.add(rg * nb);
            let mut acc = _mm_setzero_ps();
            for i in 0..nb {
                let blk = &*grp.add(i);
                prefetch_q2k_r4_next_dist::<4>(grp, end_ptr, i);
                let yb = &*y.add(i);
                let yptr = yb.qs.as_ptr();
                let y0 = _mm512_loadu_si512(yptr as *const _);
                let y1 = _mm512_loadu_si512(yptr.add(64) as *const _);
                let y2 = _mm512_loadu_si512(yptr.add(128) as *const _);
                let y3 = _mm512_loadu_si512(yptr.add(192) as *const _);
                let bs = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);

                let mut sv = [zero; 4];
                let mut mv = [_mm256_setzero_si256(); 4];
                for k in 0..4 {
                    let q_all = _mm512_loadu_si512(blk.q2[k].as_ptr() as *const _);
                    let sc_raw = _mm_loadu_si128(blk.scales[k].as_ptr() as *const __m128i);
                    let sc_lo = _mm_and_si128(sc_raw, mask_lo4);
                    let sc_hi = _mm_and_si128(_mm_srli_epi16(sc_raw, 4), mask_lo4);
                    let sc_bcast = _mm512_broadcast_i32x4(sc_lo);
                    let sc01 = _mm512_shuffle_epi8(sc_bcast, shuf_sc01);
                    let sc23 = _mm512_shuffle_epi8(sc_bcast, shuf_sc23);

                    let u0 = _mm512_and_si512(q_all, mask3);
                    let u1 = _mm512_and_si512(_mm512_srli_epi16(q_all, 2), mask3);
                    let u2 = _mm512_and_si512(_mm512_srli_epi16(q_all, 4), mask3);
                    let u3 = _mm512_and_si512(_mm512_srli_epi16(q_all, 6), mask3);

                    let dp0 = _mm512_dpbusd_epi32(zero, u0, y0);
                    let dp1 = _mm512_dpbusd_epi32(zero, u1, y1);
                    let dp2 = _mm512_dpbusd_epi32(zero, u2, y2);
                    let dp3 = _mm512_dpbusd_epi32(zero, u3, y3);

                    let p01 = _mm512_packs_epi32(dp0, dp1);
                    let p23 = _mm512_packs_epi32(dp2, dp3);
                    sv[k] = _mm512_add_epi32(
                        _mm512_madd_epi16(p01, sc01),
                        _mm512_madd_epi16(p23, sc23),
                    );
                    mv[k] = _mm256_madd_epi16(_mm256_cvtepu8_epi16(sc_hi), bs);
                }

                let isum4 = hsum4_zmm_i32(sv[0], sv[1], sv[2], sv[3]);
                let summs4 = hsum4_ymm_i32(mv[0], mv[1], mv[2], mv[3]);
                let vd = _mm_cvtph_ps(_mm_loadl_epi64(blk.d.as_ptr() as *const __m128i));
                let vdmin = _mm_cvtph_ps(_mm_loadl_epi64(blk.dmin.as_ptr() as *const __m128i));
                let term = _mm_fnmadd_ps(
                    vdmin,
                    _mm_cvtepi32_ps(summs4),
                    _mm_mul_ps(vd, _mm_cvtepi32_ps(isum4)),
                );
                acc = _mm_fmadd_ps(_mm_set1_ps(yb.d), term, acc);
            }
            store_group4(acc, rg << 2, r0, r1, out_local);
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_q2k_r4_row_mt_m2<const K: usize>(
        blk: &BlockQ2KR4,
        y_blk: *const BlockQ8K,
        vd4: __m128,
        vdmin4: __m128,
        d_lo: __m128,
        mask3: __m512i,
        shuf_sc01: __m512i,
        shuf_sc23: __m512i,
        mask_lo4: __m128i,
        sum_lo: &mut __m128,
    ) {
        let zero = _mm512_setzero_si512();
        let zero256 = _mm256_setzero_si256();
        let q_all = _mm512_loadu_si512(blk.q2[K].as_ptr() as *const _);
        let sc_raw = _mm_loadu_si128(blk.scales[K].as_ptr() as *const __m128i);
        let sc_lo = _mm_and_si128(sc_raw, mask_lo4);
        let sc_hi = _mm_and_si128(_mm_srli_epi16(sc_raw, 4), mask_lo4);
        let sc_bcast = _mm512_broadcast_i32x4(sc_lo);
        let sc01 = _mm512_shuffle_epi8(sc_bcast, shuf_sc01);
        let sc23 = _mm512_shuffle_epi8(sc_bcast, shuf_sc23);

        let u0 = _mm512_and_si512(q_all, mask3);
        let u1 = _mm512_and_si512(_mm512_srli_epi16(q_all, 2), mask3);
        let u2 = _mm512_and_si512(_mm512_srli_epi16(q_all, 4), mask3);
        let u3 = _mm512_and_si512(_mm512_srli_epi16(q_all, 6), mask3);

        let yp0 = (*y_blk).qs.as_ptr();
        let dp00 = _mm512_dpbusd_epi32(zero, u0, _mm512_loadu_si512(yp0 as *const _));
        let dp01 = _mm512_dpbusd_epi32(zero, u1, _mm512_loadu_si512(yp0.add(64) as *const _));
        let dp02 = _mm512_dpbusd_epi32(zero, u2, _mm512_loadu_si512(yp0.add(128) as *const _));
        let dp03 = _mm512_dpbusd_epi32(zero, u3, _mm512_loadu_si512(yp0.add(192) as *const _));
        let acc0 = _mm512_add_epi32(
            _mm512_madd_epi16(_mm512_packs_epi32(dp00, dp01), sc01),
            _mm512_madd_epi16(_mm512_packs_epi32(dp02, dp03), sc23),
        );

        let yp1 = (*y_blk.add(1)).qs.as_ptr();
        let dp10 = _mm512_dpbusd_epi32(zero, u0, _mm512_loadu_si512(yp1 as *const _));
        let dp11 = _mm512_dpbusd_epi32(zero, u1, _mm512_loadu_si512(yp1.add(64) as *const _));
        let dp12 = _mm512_dpbusd_epi32(zero, u2, _mm512_loadu_si512(yp1.add(128) as *const _));
        let dp13 = _mm512_dpbusd_epi32(zero, u3, _mm512_loadu_si512(yp1.add(192) as *const _));
        let acc1 = _mm512_add_epi32(
            _mm512_madd_epi16(_mm512_packs_epi32(dp10, dp11), sc01),
            _mm512_madd_epi16(_mm512_packs_epi32(dp12, dp13), sc23),
        );

        let tot_sv_lo = hsum4_zmm_i32(acc0, acc1, zero, zero);
        let mins_i16 = _mm256_cvtepu8_epi16(sc_hi);
        let mv0 = _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk).bsums.as_ptr() as *const __m256i));
        let mv1 = _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk.add(1)).bsums.as_ptr() as *const __m256i));
        let tot_mv_lo = hsum4_ymm_i32(mv0, mv1, zero256, zero256);

        let vd_k = match K {
            0 => _mm_shuffle_ps(vd4, vd4, 0x00),
            1 => _mm_shuffle_ps(vd4, vd4, 0x55),
            2 => _mm_shuffle_ps(vd4, vd4, 0xAA),
            _ => _mm_shuffle_ps(vd4, vd4, 0xFF),
        };
        let vdmin_k = match K {
            0 => _mm_shuffle_ps(vdmin4, vdmin4, 0x00),
            1 => _mm_shuffle_ps(vdmin4, vdmin4, 0x55),
            2 => _mm_shuffle_ps(vdmin4, vdmin4, 0xAA),
            _ => _mm_shuffle_ps(vdmin4, vdmin4, 0xFF),
        };
        let term_lo = _mm_fnmadd_ps(
            vdmin_k,
            _mm_cvtepi32_ps(tot_mv_lo),
            _mm_mul_ps(vd_k, _mm_cvtepi32_ps(tot_sv_lo)),
        );
        *sum_lo = _mm_fmadd_ps(d_lo, term_lo, *sum_lo);
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_q2k_r4_row_mt_lut4<const M: usize, const K: usize>(
        blk: &BlockQ2KR4,
        y_blk: *const BlockQ8K,
        vd4: __m128,
        vdmin4: __m128,
        d_lo: __m128,
        d_hi: __m128,
        mask3: __m512i,
        lane_off: __m512i,
        mult_lut4: __m512i,
        mask_lo4: __m128i,
        sum_lo: &mut __m128,
        sum_hi: &mut __m128,
    ) {
        let zero = _mm512_setzero_si512();
        let zero256 = _mm256_setzero_si256();
        let q_all = _mm512_loadu_si512(blk.q2[K].as_ptr() as *const _);
        let sc_raw = _mm_loadu_si128(blk.scales[K].as_ptr() as *const __m128i);
        let sc_lo = _mm_and_si128(sc_raw, mask_lo4);
        let sc_hi = _mm_and_si128(_mm_srli_epi16(sc_raw, 4), mask_lo4);
        let lut_all = _mm512_mullo_epi32(_mm512_cvtepu8_epi32(sc_lo), mult_lut4);

        let mut acc = [zero; 8];
        let lut0 = _mm512_shuffle_i32x4::<0x00>(lut_all, lut_all);
        let ws0 = _mm512_shuffle_epi8(
            lut0,
            _mm512_ternarylogic_epi32::<0xEA>(q_all, mask3, lane_off),
        );
        for t in 0..M {
            let yp = (*y_blk.add(t)).qs.as_ptr();
            acc[t] = _mm512_dpbusd_epi32(zero, ws0, _mm512_loadu_si512(yp as *const _));
        }
        let lut1 = _mm512_shuffle_i32x4::<0x55>(lut_all, lut_all);
        let ws1 = _mm512_shuffle_epi8(
            lut1,
            _mm512_ternarylogic_epi32::<0xEA>(_mm512_srli_epi16(q_all, 2), mask3, lane_off),
        );
        for t in 0..M {
            let yp = (*y_blk.add(t)).qs.as_ptr().add(64);
            acc[t] = _mm512_dpbusd_epi32(acc[t], ws1, _mm512_loadu_si512(yp as *const _));
        }
        let lut2 = _mm512_shuffle_i32x4::<0xAA>(lut_all, lut_all);
        let ws2 = _mm512_shuffle_epi8(
            lut2,
            _mm512_ternarylogic_epi32::<0xEA>(_mm512_srli_epi16(q_all, 4), mask3, lane_off),
        );
        for t in 0..M {
            let yp = (*y_blk.add(t)).qs.as_ptr().add(128);
            acc[t] = _mm512_dpbusd_epi32(acc[t], ws2, _mm512_loadu_si512(yp as *const _));
        }
        let lut3 = _mm512_shuffle_i32x4::<0xFF>(lut_all, lut_all);
        let ws3 = _mm512_shuffle_epi8(
            lut3,
            _mm512_ternarylogic_epi32::<0xEA>(_mm512_srli_epi16(q_all, 6), mask3, lane_off),
        );
        for t in 0..M {
            let yp = (*y_blk.add(t)).qs.as_ptr().add(192);
            acc[t] = _mm512_dpbusd_epi32(acc[t], ws3, _mm512_loadu_si512(yp as *const _));
        }

        let tot_sv_lo = hsum4_zmm_i32(
            acc[0],
            acc[1],
            acc[2],
            if M > 3 { acc[3] } else { zero },
        );
        let mins_i16 = _mm256_cvtepu8_epi16(sc_hi);
        let mv0 = _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk).bsums.as_ptr() as *const __m256i));
        let mv1 = _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk.add(1)).bsums.as_ptr() as *const __m256i));
        let mv2 = _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk.add(2)).bsums.as_ptr() as *const __m256i));
        let mv3 = if M > 3 {
            _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk.add(3)).bsums.as_ptr() as *const __m256i))
        } else {
            zero256
        };
        let tot_mv_lo = hsum4_ymm_i32(mv0, mv1, mv2, mv3);

        let vd_k = match K {
            0 => _mm_shuffle_ps(vd4, vd4, 0x00),
            1 => _mm_shuffle_ps(vd4, vd4, 0x55),
            2 => _mm_shuffle_ps(vd4, vd4, 0xAA),
            _ => _mm_shuffle_ps(vd4, vd4, 0xFF),
        };
        let vdmin_k = match K {
            0 => _mm_shuffle_ps(vdmin4, vdmin4, 0x00),
            1 => _mm_shuffle_ps(vdmin4, vdmin4, 0x55),
            2 => _mm_shuffle_ps(vdmin4, vdmin4, 0xAA),
            _ => _mm_shuffle_ps(vdmin4, vdmin4, 0xFF),
        };
        let term_lo = _mm_fnmadd_ps(
            vdmin_k,
            _mm_cvtepi32_ps(tot_mv_lo),
            _mm_mul_ps(vd_k, _mm_cvtepi32_ps(tot_sv_lo)),
        );
        *sum_lo = _mm_fmadd_ps(d_lo, term_lo, *sum_lo);

        if M == 5 {
            let sv4 = hsum1_ymm_i32(fold512_to_256(acc[4]));
            let mv4_v = _mm256_madd_epi16(
                mins_i16,
                _mm256_loadu_si256((*y_blk.add(4)).bsums.as_ptr() as *const __m256i),
            );
            let mv4 = hsum1_ymm_i32(mv4_v);
            let z_ps = _mm_setzero_ps();
            let term4 = _mm_fnmadd_ss(
                vdmin_k,
                _mm_cvtsi32_ss(z_ps, mv4),
                _mm_mul_ss(vd_k, _mm_cvtsi32_ss(z_ps, sv4)),
            );
            *sum_hi = _mm_fmadd_ss(d_hi, term4, *sum_hi);
        } else if M > 5 {
            let tot_sv_hi = hsum4_zmm_i32(
                acc[4],
                acc[5],
                if M > 6 { acc[6] } else { zero },
                if M > 7 { acc[7] } else { zero },
            );
            let mv4 = _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk.add(4)).bsums.as_ptr() as *const __m256i));
            let mv5 = _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk.add(5)).bsums.as_ptr() as *const __m256i));
            let mv6 = if M > 6 {
                _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk.add(6)).bsums.as_ptr() as *const __m256i))
            } else {
                zero256
            };
            let mv7 = if M > 7 {
                _mm256_madd_epi16(mins_i16, _mm256_loadu_si256((*y_blk.add(7)).bsums.as_ptr() as *const __m256i))
            } else {
                zero256
            };
            let tot_mv_hi = hsum4_ymm_i32(mv4, mv5, mv6, mv7);
            let term_hi = _mm_fnmadd_ps(
                vdmin_k,
                _mm_cvtepi32_ps(tot_mv_hi),
                _mm_mul_ps(vd_k, _mm_cvtepi32_ps(tot_sv_hi)),
            );
            *sum_hi = _mm_fmadd_ps(d_hi, term_hi, *sum_hi);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
    pub unsafe fn matmul_q2_k_r4_mt<const M: usize>(
        r4_ptr: *const BlockQ2KR4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8K,
        out_local: *mut f32,
        out_stride: usize,
    ) {
        let mask3 = _mm512_set1_epi8(3);
        let mask_lo4 = _mm_set1_epi8(0x0F);

        let rg_start = r0 >> 2;
        let rg_end = (r1 + 3) >> 2;
        let end_ptr = r4_ptr.add(rg_end * nb);
        if M == 2 {
            let shuf_sc01 = _mm512_loadu_si512(Q2K_SHUF_SC01.as_ptr() as *const _);
            let shuf_sc23 = _mm512_loadu_si512(Q2K_SHUF_SC23.as_ptr() as *const _);
            for rg in rg_start..rg_end {
                let grp = r4_ptr.add(rg * nb);
                let mut sum_lo = [_mm_setzero_ps(); 4];
                for i in 0..nb {
                    let blk = &*grp.add(i);
                    prefetch_q2k_r4_next_dist::<2>(grp, end_ptr, i);
                    let y_blk = y_packed.add(i * 2);
                    let vd4 = _mm_cvtph_ps(_mm_loadl_epi64(blk.d.as_ptr() as *const __m128i));
                    let vdmin4 = _mm_cvtph_ps(_mm_loadl_epi64(blk.dmin.as_ptr() as *const __m128i));
                    let d_lo = _mm_set_ps(0.0, 0.0, (*y_blk.add(1)).d, (*y_blk).d);
                    eval_q2k_r4_row_mt_m2::<0>(
                        blk, y_blk, vd4, vdmin4, d_lo, mask3, shuf_sc01, shuf_sc23, mask_lo4, &mut sum_lo[0],
                    );
                    eval_q2k_r4_row_mt_m2::<1>(
                        blk, y_blk, vd4, vdmin4, d_lo, mask3, shuf_sc01, shuf_sc23, mask_lo4, &mut sum_lo[1],
                    );
                    eval_q2k_r4_row_mt_m2::<2>(
                        blk, y_blk, vd4, vdmin4, d_lo, mask3, shuf_sc01, shuf_sc23, mask_lo4, &mut sum_lo[2],
                    );
                    eval_q2k_r4_row_mt_m2::<3>(
                        blk, y_blk, vd4, vdmin4, d_lo, mask3, shuf_sc01, shuf_sc23, mask_lo4, &mut sum_lo[3],
                    );
                }
                let r_base = rg << 2;
                let (c0, c1, _, _) = transpose4_ps(sum_lo[0], sum_lo[1], sum_lo[2], sum_lo[3]);
                store_group4(c0, r_base, r0, r1, out_local);
                store_group4(c1, r_base, r0, r1, out_local.add(out_stride));
            }
            return;
        }

        let lane_off = _mm512_load_si512(LANE_OFF_LUT4.0.as_ptr() as *const __m512i);
        let mult_lut4 = _mm512_set1_epi32(0x0302_0100u32 as i32);
        for rg in rg_start..rg_end {
            let grp = r4_ptr.add(rg * nb);
            let mut sum_lo = [_mm_setzero_ps(); 4];
            let mut sum_hi = [_mm_setzero_ps(); 4];
            for i in 0..nb {
                let blk = &*grp.add(i);
                prefetch_q2k_r4_next_dist::<2>(grp, end_ptr, i);
                let y_blk = y_packed.add(i * M);
                let vd4 = _mm_cvtph_ps(_mm_loadl_epi64(blk.d.as_ptr() as *const __m128i));
                let vdmin4 = _mm_cvtph_ps(_mm_loadl_epi64(blk.dmin.as_ptr() as *const __m128i));
                let d_lo = _mm_set_ps(
                    if M > 3 { (*y_blk.add(3)).d } else { 0.0 },
                    (*y_blk.add(2)).d,
                    (*y_blk.add(1)).d,
                    (*y_blk).d,
                );
                let d_hi = if M > 4 {
                    _mm_set_ps(
                        if M > 7 { (*y_blk.add(7)).d } else { 0.0 },
                        if M > 6 { (*y_blk.add(6)).d } else { 0.0 },
                        if M > 5 { (*y_blk.add(5)).d } else { 0.0 },
                        (*y_blk.add(4)).d,
                    )
                } else {
                    _mm_setzero_ps()
                };

                eval_q2k_r4_row_mt_lut4::<M, 0>(
                    blk, y_blk, vd4, vdmin4, d_lo, d_hi, mask3, lane_off, mult_lut4, mask_lo4, &mut sum_lo[0], &mut sum_hi[0],
                );
                eval_q2k_r4_row_mt_lut4::<M, 1>(
                    blk, y_blk, vd4, vdmin4, d_lo, d_hi, mask3, lane_off, mult_lut4, mask_lo4, &mut sum_lo[1], &mut sum_hi[1],
                );
                eval_q2k_r4_row_mt_lut4::<M, 2>(
                    blk, y_blk, vd4, vdmin4, d_lo, d_hi, mask3, lane_off, mult_lut4, mask_lo4, &mut sum_lo[2], &mut sum_hi[2],
                );
                eval_q2k_r4_row_mt_lut4::<M, 3>(
                    blk, y_blk, vd4, vdmin4, d_lo, d_hi, mask3, lane_off, mult_lut4, mask_lo4, &mut sum_lo[3], &mut sum_hi[3],
                );
            }
            let r_base = rg << 2;
            let (c0, c1, c2, c3) = transpose4_ps(sum_lo[0], sum_lo[1], sum_lo[2], sum_lo[3]);
            store_group4(c0, r_base, r0, r1, out_local);
            store_group4(c1, r_base, r0, r1, out_local.add(out_stride));
            store_group4(c2, r_base, r0, r1, out_local.add(2 * out_stride));
            if M > 3 {
                store_group4(c3, r_base, r0, r1, out_local.add(3 * out_stride));
            }
            if M > 4 {
                let (c4, c5, c6, c7) = transpose4_ps(sum_hi[0], sum_hi[1], sum_hi[2], sum_hi[3]);
                store_group4(c4, r_base, r0, r1, out_local.add(4 * out_stride));
                if M > 5 {
                    store_group4(c5, r_base, r0, r1, out_local.add(5 * out_stride));
                }
                if M > 6 {
                    store_group4(c6, r_base, r0, r1, out_local.add(6 * out_stride));
                }
                if M > 7 {
                    store_group4(c7, r_base, r0, r1, out_local.add(7 * out_stride));
                }
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn matmul_q2_k_r4_packed_slice(
    r4_ptr: *const BlockQ2KR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    m: usize,
    out_local: *mut f32,
    out_stride: usize,
) {
    if r0 >= r1 || m == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni_cached() {
        match m {
            1 => q2k_r4_avx512::matmul_q2_k_r4_m1(r4_ptr, nb, r0, r1, y_packed, out_local),
            2 => q2k_r4_avx512::matmul_q2_k_r4_mt::<2>(r4_ptr, nb, r0, r1, y_packed, out_local, out_stride),
            3 => q2k_r4_avx512::matmul_q2_k_r4_mt::<3>(r4_ptr, nb, r0, r1, y_packed, out_local, out_stride),
            4 => q2k_r4_avx512::matmul_q2_k_r4_mt::<4>(r4_ptr, nb, r0, r1, y_packed, out_local, out_stride),
            5 => q2k_r4_avx512::matmul_q2_k_r4_mt::<5>(r4_ptr, nb, r0, r1, y_packed, out_local, out_stride),
            6 => q2k_r4_avx512::matmul_q2_k_r4_mt::<6>(r4_ptr, nb, r0, r1, y_packed, out_local, out_stride),
            7 => q2k_r4_avx512::matmul_q2_k_r4_mt::<7>(r4_ptr, nb, r0, r1, y_packed, out_local, out_stride),
            8 => q2k_r4_avx512::matmul_q2_k_r4_mt::<8>(r4_ptr, nb, r0, r1, y_packed, out_local, out_stride),
            _ => matmul_q2_k_r4_scalar(r4_ptr, nb, r0, r1, y_packed, m, out_local, out_stride),
        }
        return;
    }
    matmul_q2_k_r4_scalar(r4_ptr, nb, r0, r1, y_packed, m, out_local, out_stride);
}

pub fn repack_q2_k_r4_safe(raw: &[u8], nrows: usize, nb: usize) -> Vec<BlockQ2KR4> {
    let need = nrows
        .checked_mul(nb)
        .and_then(|v| v.checked_mul(BLOCK_Q2_K_BYTES))
        .expect("repack_q2_k_r4_safe size overflow");
    assert!(
        raw.len() >= need,
        "repack_q2_k_r4_safe raw len {} < {need}",
        raw.len()
    );
    let ng = r4_n_groups(nrows);
    let mut r4 = vec![BlockQ2KR4::default(); ng * nb];
    // SAFETY: raw length verified >= nrows * nb * BLOCK_Q2_K_BYTES and r4 has ng * nb writable slots.
    unsafe {
        repack_q2_k_r4_range(raw, nrows, nb, r4.as_mut_ptr(), 0, ng);
    }
    r4
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_q2_k_r4_packed_safe(
    r4: &[BlockQ2KR4],
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: &[BlockQ8K],
    m: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    assert!(r0 <= r1);
    if r0 == r1 || m == 0 {
        return;
    }
    let need_r4 = r4_n_groups(r1).checked_mul(nb).expect("r4 len overflow");
    assert!(r4.len() >= need_r4, "r4 len {} < {need_r4}", r4.len());
    let need_y = nb.checked_mul(m).expect("y_packed len overflow");
    assert!(
        y_packed.len() >= need_y,
        "y_packed len {} < {need_y}",
        y_packed.len()
    );
    let local_rows = r1 - r0;
    let need_out = (m - 1)
        .checked_mul(out_stride)
        .and_then(|v| v.checked_add(local_rows))
        .expect("out len overflow");
    assert!(out.len() >= need_out, "out len {} < {need_out}", out.len());
    // SAFETY: All r4, y_packed, and output slice bounds are asserted above.
    unsafe {
        matmul_q2_k_r4_packed_slice(
            r4.as_ptr(),
            nb,
            r0,
            r1,
            y_packed.as_ptr(),
            m,
            out.as_mut_ptr(),
            out_stride,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_q2_k_r4_scalar_safe(
    r4: &[BlockQ2KR4],
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: &[BlockQ8K],
    m: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    assert!(r0 <= r1);
    if r0 == r1 || m == 0 {
        return;
    }
    let need_r4 = r4_n_groups(r1).checked_mul(nb).expect("r4 len overflow");
    assert!(r4.len() >= need_r4, "r4 len {} < {need_r4}", r4.len());
    let need_y = nb.checked_mul(m).expect("y_packed len overflow");
    assert!(
        y_packed.len() >= need_y,
        "y_packed len {} < {need_y}",
        y_packed.len()
    );
    let local_rows = r1 - r0;
    let need_out = (m - 1)
        .checked_mul(out_stride)
        .and_then(|v| v.checked_add(local_rows))
        .expect("out len overflow");
    assert!(out.len() >= need_out, "out len {} < {need_out}", out.len());
    // SAFETY: All r4, y_packed, and output slice bounds are asserted above.
    unsafe {
        matmul_q2_k_r4_scalar(
            r4.as_ptr(),
            nb,
            r0,
            r1,
            y_packed.as_ptr(),
            m,
            out.as_mut_ptr(),
            out_stride,
        );
    }
}

#[derive(Clone, Copy)]
struct DsparkR4ExpertPtrs {
    gate_ptr: *const BlockQ2KR4,
    up_ptr: *const BlockQ2KR4,
    down_ptr: *const BlockQ2KR4,
}

unsafe impl Send for DsparkR4ExpertPtrs {}
unsafe impl Sync for DsparkR4ExpertPtrs {}

pub(crate) struct DsparkQ2KR4Cache {
    _arena: ThpArena,
    n_expert: usize,
    ptrs: Vec<DsparkR4ExpertPtrs>,
    total_bytes: usize,
}

unsafe impl Send for DsparkQ2KR4Cache {}
unsafe impl Sync for DsparkQ2KR4Cache {}

impl DsparkQ2KR4Cache {
    fn build_all(
        layers: &[DsparkDeviceLayer],
        n_expert: usize,
        d: usize,
        ff: usize,
        pool: &Dsv41CpuPool,
        drop_raw_mmap: bool,
        drop_gguf: Option<(&GgufModel, &DsparkGgufManifest)>,
    ) -> Option<Self> {
        if layers.is_empty()
            || !layers.iter().all(|l| {
                l.routed_cpu.gate_ty == GgmlType::Q2_K
                    && l.routed_cpu.up_ty == GgmlType::Q2_K
                    && l.routed_cpu.down_ty == GgmlType::Q2_K
            })
        {
            return None;
        }
        let nb_d = d / QK_K;
        let nb_ff = ff / QK_K;
        let gate_r4_bytes = q2_k_r4_matrix_bytes(ff, nb_d);
        let up_r4_bytes = q2_k_r4_matrix_bytes(ff, nb_d);
        let down_r4_bytes = q2_k_r4_matrix_bytes(d, nb_ff);
        let ng_ff = r4_n_groups(ff);
        let ng_d = r4_n_groups(d);

        let arena = ThpArena::new();
        let total_exps = layers.len() * n_expert;
        let mut ptrs = Vec::with_capacity(total_exps);
        for _ in 0..total_exps {
            let g = arena.alloc_aligned64(gate_r4_bytes) as *const BlockQ2KR4;
            let u = arena.alloc_aligned64(up_r4_bytes) as *const BlockQ2KR4;
            let dn = arena.alloc_aligned64(down_r4_bytes) as *const BlockQ2KR4;
            ptrs.push(DsparkR4ExpertPtrs {
                gate_ptr: g,
                up_ptr: u,
                down_ptr: dn,
            });
        }
        arena.finalize_hugepages();

        #[cfg(target_os = "linux")]
        let done_via_pread = if let Some((gguf, man)) = drop_gguf {
            Self::try_repack_all_pread(
                layers,
                &ptrs,
                n_expert,
                d,
                ff,
                nb_d,
                nb_ff,
                ng_d,
                ng_ff,
                pool,
                drop_raw_mmap,
                gguf,
                man,
            )
        } else {
            false
        };
        #[cfg(not(target_os = "linux"))]
        let done_via_pread = false;

        if !done_via_pread {
            struct LayerBuildCtx<'a> {
                routed: &'a LayerMoERef,
                layer_ptrs: &'a [DsparkR4ExpertPtrs],
                d: usize,
                ff: usize,
                nb_d: usize,
                nb_ff: usize,
                ng_d: usize,
                ng_ff: usize,
            }

            for (il, lyr) in layers.iter().enumerate() {
                let r = &lyr.routed_cpu;
                if il == 0 {
                    madvise_willneed(r.gate_ptr, r.gate_mat_bytes * n_expert);
                    madvise_willneed(r.up_ptr, r.up_mat_bytes * n_expert);
                    madvise_willneed(r.down_ptr, r.down_mat_bytes * n_expert);
                }
                if let Some(next_lyr) = layers.get(il + 1) {
                    let nr = &next_lyr.routed_cpu;
                    madvise_willneed(nr.gate_ptr, nr.gate_mat_bytes * n_expert);
                    madvise_willneed(nr.up_ptr, nr.up_mat_bytes * n_expert);
                    madvise_willneed(nr.down_ptr, nr.down_mat_bytes * n_expert);
                }

                let base = il * n_expert;
                let bctx = LayerBuildCtx {
                    routed: r,
                    layer_ptrs: &ptrs[base..base + n_expert],
                    d,
                    ff,
                    nb_d,
                    nb_ff,
                    ng_d,
                    ng_ff,
                };
                // SAFETY: each worker writes disjoint expert output slices allocated from arena and reads valid mmap slices.
                pool.parallel_for(n_expert, &bctx, |c, eid| unsafe {
                    let rr = c.routed;
                    let p = c.layer_ptrs[eid];
                    let g_raw = core::slice::from_raw_parts(
                        rr.gate_ptr.add(eid * rr.gate_mat_bytes),
                        rr.gate_mat_bytes,
                    );
                    let u_raw = core::slice::from_raw_parts(
                        rr.up_ptr.add(eid * rr.up_mat_bytes),
                        rr.up_mat_bytes,
                    );
                    let d_raw = core::slice::from_raw_parts(
                        rr.down_ptr.add(eid * rr.down_mat_bytes),
                        rr.down_mat_bytes,
                    );
                    repack_q2_k_r4_range(g_raw, c.ff, c.nb_d, p.gate_ptr as *mut BlockQ2KR4, 0, c.ng_ff);
                    repack_q2_k_r4_range(u_raw, c.ff, c.nb_d, p.up_ptr as *mut BlockQ2KR4, 0, c.ng_ff);
                    repack_q2_k_r4_range(d_raw, c.d, c.nb_ff, p.down_ptr as *mut BlockQ2KR4, 0, c.ng_d);
                });

                if drop_raw_mmap {
                    madvise_dontneed(r.gate_ptr, r.gate_mat_bytes * n_expert);
                    madvise_dontneed(r.up_ptr, r.up_mat_bytes * n_expert);
                    madvise_dontneed(r.down_ptr, r.down_mat_bytes * n_expert);
                    if let Some((gguf, man)) = drop_gguf {
                        if let Some(lm) = man.layers.get(il) {
                            for tname in [
                                &lm.ffn_gate_exps.name,
                                &lm.ffn_up_exps.name,
                                &lm.ffn_down_exps.name,
                            ] {
                                if let Some((f, off, nbytes)) = gguf.tensor_file_loc(tname) {
                                    fadvise_dontneed_file(f, off, nbytes);
                                }
                            }
                        }
                    }
                }
            }
        }

        arena.finalize_hugepages();

        let total_bytes = arena.allocated_bytes();
        Some(Self {
            _arena: arena,
            n_expert,
            ptrs,
            total_bytes,
        })
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn try_repack_all_pread(
        layers: &[DsparkDeviceLayer],
        ptrs: &[DsparkR4ExpertPtrs],
        n_expert: usize,
        d: usize,
        ff: usize,
        nb_d: usize,
        nb_ff: usize,
        ng_d: usize,
        ng_ff: usize,
        pool: &Dsv41CpuPool,
        drop_raw_mmap: bool,
        gguf: &GgufModel,
        man: &DsparkGgufManifest,
    ) -> bool {
        if n_expert == 0 || layers.len() != man.layers.len() {
            return false;
        }
        let mut tasks = Vec::with_capacity(layers.len() * 3);
        for (il, (lyr, lm)) in layers.iter().zip(man.layers.iter()).enumerate() {
            let r = &lyr.routed_cpu;
            let specs = [
                (0u8, &lm.ffn_gate_exps.name, r.gate_ptr as usize, r.gate_mat_bytes),
                (1u8, &lm.ffn_up_exps.name, r.up_ptr as usize, r.up_mat_bytes),
                (2u8, &lm.ffn_down_exps.name, r.down_ptr as usize, r.down_mat_bytes),
            ];
            for (kind, tname, raw_ptr, mat_bytes) in specs {
                let Some((file, file_off, nbytes)) = gguf.tensor_file_loc(tname) else {
                    return false;
                };
                if mat_bytes == 0 || nbytes < n_expert.saturating_mul(mat_bytes) {
                    return false;
                }
                tasks.push(DsparkPreadTask {
                    file,
                    file_off,
                    nbytes,
                    raw_ptr,
                    mat_bytes,
                    il,
                    kind,
                });
            }
        }
        Self::run_seq_pread_repack(
            &mut tasks,
            ptrs,
            n_expert,
            d,
            ff,
            nb_d,
            nb_ff,
            ng_d,
            ng_ff,
            Some(pool),
            drop_raw_mmap,
        )
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn run_seq_pread_repack(
        tasks: &mut [DsparkPreadTask<'_>],
        ptrs: &[DsparkR4ExpertPtrs],
        n_expert: usize,
        d: usize,
        ff: usize,
        nb_d: usize,
        nb_ff: usize,
        ng_d: usize,
        ng_ff: usize,
        pool: Option<&Dsv41CpuPool>,
        drop_raw_mmap: bool,
    ) -> bool {
        use std::os::unix::fs::FileExt;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::mpsc;

        tasks.sort_unstable_by_key(|t| t.file_off);
        for t in tasks.iter() {
            fadvise_sequential_file(t.file, t.file_off, t.nbytes);
        }
        let max_mat = tasks.iter().map(|t| t.mat_bytes).max().unwrap_or(0);
        if tasks.is_empty() || max_mat == 0 {
            return false;
        }

        const BATCH: usize = 4;
        const RING_BUFS: usize = 3;
        let (work_tx, work_rx) = mpsc::sync_channel::<(usize, usize, usize, Vec<u8>)>(RING_BUFS);
        let (free_tx, free_rx) = mpsc::sync_channel::<Vec<u8>>(RING_BUFS);
        for _ in 0..RING_BUFS {
            let _ = free_tx.send(vec![0u8; BATCH * max_mat]);
        }

        let ok = AtomicBool::new(true);
        let tasks_ref: &[DsparkPreadTask<'_>] = tasks;
        std::thread::scope(|scope| {
            let ok_r = &ok;
            scope.spawn(move || {
                for (tidx, task) in tasks_ref.iter().enumerate() {
                    let mut eid0 = 0usize;
                    while eid0 < n_expert {
                        if !ok_r.load(Ordering::Relaxed) {
                            return;
                        }
                        let Ok(mut buf) = free_rx.recv() else {
                            return;
                        };
                        let cnt = (n_expert - eid0).min(BATCH);
                        let len = cnt * task.mat_bytes;
                        let off = task.file_off + (eid0 * task.mat_bytes) as u64;
                        if task.file.read_exact_at(&mut buf[..len], off).is_err() {
                            ok_r.store(false, Ordering::Relaxed);
                            return;
                        }
                        if work_tx.send((tidx, eid0, cnt, buf)).is_err() {
                            return;
                        }
                        eid0 += cnt;
                    }
                    if drop_raw_mmap {
                        fadvise_dontneed_file(task.file, task.file_off, task.nbytes);
                    }
                }
            });

            while let Ok((tidx, eid0, cnt, buf)) = work_rx.recv() {
                let task = &tasks_ref[tidx];
                let layer_ptrs = &ptrs[task.il * n_expert..(task.il + 1) * n_expert];
                if let Some(p) = pool {
                    struct BatchCtx<'a> {
                        buf: &'a [u8],
                        layer_ptrs: &'a [DsparkR4ExpertPtrs],
                        eid0: usize,
                        mat_bytes: usize,
                        kind: u8,
                        d: usize,
                        ff: usize,
                        nb_d: usize,
                        nb_ff: usize,
                        ng_d: usize,
                        ng_ff: usize,
                    }
                    let bctx = BatchCtx {
                        buf: &buf,
                        layer_ptrs,
                        eid0,
                        mat_bytes: task.mat_bytes,
                        kind: task.kind,
                        d,
                        ff,
                        nb_d,
                        nb_ff,
                        ng_d,
                        ng_ff,
                    };
                    // SAFETY: each li in 0..cnt writes a disjoint expert buffer in ThpArena.
                    p.parallel_for(cnt, &bctx, |c, li| unsafe {
                        let ptr = c.layer_ptrs[c.eid0 + li];
                        let src = &c.buf[li * c.mat_bytes..(li + 1) * c.mat_bytes];
                        match c.kind {
                            0 => repack_q2_k_r4_range(src, c.ff, c.nb_d, ptr.gate_ptr as *mut BlockQ2KR4, 0, c.ng_ff),
                            1 => repack_q2_k_r4_range(src, c.ff, c.nb_d, ptr.up_ptr as *mut BlockQ2KR4, 0, c.ng_ff),
                            _ => repack_q2_k_r4_range(src, c.d, c.nb_ff, ptr.down_ptr as *mut BlockQ2KR4, 0, c.ng_d),
                        }
                    });
                } else {
                    let mid = cnt / 2;
                    let buf_ref: &[u8] = &buf;
                    std::thread::scope(|rs| {
                        let run_range = |lo: usize, hi: usize| {
                            for li in lo..hi {
                                let ptr = layer_ptrs[eid0 + li];
                                let src = &buf_ref[li * task.mat_bytes..(li + 1) * task.mat_bytes];
                                // SAFETY: each li in [lo, hi) writes a disjoint expert buffer in ThpArena.
                                unsafe {
                                    match task.kind {
                                        0 => repack_q2_k_r4_range(src, ff, nb_d, ptr.gate_ptr as *mut BlockQ2KR4, 0, ng_ff),
                                        1 => repack_q2_k_r4_range(src, ff, nb_d, ptr.up_ptr as *mut BlockQ2KR4, 0, ng_ff),
                                        _ => repack_q2_k_r4_range(src, d, nb_ff, ptr.down_ptr as *mut BlockQ2KR4, 0, ng_d),
                                    }
                                }
                            }
                        };
                        if mid > 0 && mid < cnt {
                            rs.spawn(move || run_range(mid, cnt));
                            run_range(0, mid);
                        } else {
                            run_range(0, cnt);
                        }
                    });
                }
                let _ = free_tx.send(buf);
            }
        });

        if drop_raw_mmap {
            for t in tasks.iter() {
                if t.raw_ptr != 0 {
                    madvise_dontneed(t.raw_ptr as *const u8, t.nbytes);
                }
                fadvise_dontneed_file(t.file, t.file_off, t.nbytes);
            }
        }
        ok.load(Ordering::Relaxed)
    }

    #[cfg(target_os = "linux")]
    fn build_bundle_two_phase(
        gguf_path: &Path,
        non_moe_tx: std::sync::mpsc::SyncSender<Option<DsparkPreloadNonMoe>>,
        cancel: &std::sync::atomic::AtomicBool,
        r4_ready: &std::sync::atomic::AtomicBool,
        done_sig: &(std::sync::Mutex<bool>, std::sync::Condvar),
    ) -> Option<(Self, u64)> {
        use std::collections::BTreeMap;
        use std::os::unix::fs::{FileExt, OpenOptionsExt};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::mpsc;

        struct ReadyOnDrop<'a> {
            flag: &'a AtomicBool,
            sig: &'a (std::sync::Mutex<bool>, std::sync::Condvar),
        }
        impl Drop for ReadyOnDrop<'_> {
            fn drop(&mut self) {
                self.flag.store(true, Ordering::Release);
                let mut done = self.sig.0.lock().unwrap();
                *done = true;
                self.sig.1.notify_all();
            }
        }
        let _ready_guard = ReadyOnDrop {
            flag: r4_ready,
            sig: done_sig,
        };
        let _pause_r4 = R4IdlePauseGuard::new();

        const DIRECT_ALIGN: usize = 4096;
        const CHUNK_BYTES: usize = 16 * 1024 * 1024;
        const GAP_SEEK_BYTES: u64 = 4 * 1024 * 1024;
        const RING_BUFS: usize = 4;
        const N_WORKERS: usize = 6;

        #[cfg(target_arch = "x86_64")]
        const LINUX_O_DIRECT: i32 = 0x4000;
        #[cfg(target_arch = "aarch64")]
        const LINUX_O_DIRECT: i32 = 0x10000;
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        const LINUX_O_DIRECT: i32 = 0;

        struct AlignedDirectBuf {
            raw: Vec<u8>,
            off: usize,
        }
        impl AlignedDirectBuf {
            fn new(cap: usize) -> Self {
                let raw = vec![0u8; cap + DIRECT_ALIGN];
                let rem = (raw.as_ptr() as usize) & (DIRECT_ALIGN - 1);
                let off = if rem == 0 { 0 } else { DIRECT_ALIGN - rem };
                debug_assert!((((raw.as_ptr() as usize) + off) & (DIRECT_ALIGN - 1)) == 0);
                Self { raw, off }
            }
            #[inline]
            fn as_slice(&self, len: usize) -> &[u8] {
                &self.raw[self.off..self.off + len]
            }
            #[inline]
            fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
                &mut self.raw[self.off..self.off + len]
            }
        }

        #[derive(Clone, Copy)]
        struct NonMoeSlice {
            file_off: u64,
            nbytes: usize,
            idx: usize,
        }
        impl NonMoeSlice {
            #[inline]
            fn end(&self) -> u64 {
                self.file_off + self.nbytes as u64
            }
        }

        #[derive(Clone, Copy)]
        struct MoeSlice {
            file_off: u64,
            nbytes: usize,
            il: usize,
            kind: u8,
            eid: usize,
        }
        impl MoeSlice {
            #[inline]
            fn end(&self) -> u64 {
                self.file_off + self.nbytes as u64
            }
        }

        let t0 = Instant::now();
        let (
            n_layers,
            n_expert,
            d,
            ff,
            non_moe_names,
            mut non_moe_vecs,
            mut non_moe_slices,
            mut moe_slices,
            max_moe_bytes,
            total_moe_experts,
        ) = {
            let gguf = GgufModel::open(gguf_path).ok()?;
            let cfg = Dspark1017Config::from_gguf(&gguf).ok()?;
            let man = DsparkGgufManifest::from_gguf(&gguf, &cfg).ok()?;
            let n_expert = cfg.n_expert;
            let d = cfg.n_embd;
            let ff = cfg.n_ff;
            if n_expert == 0
                || man.layers.is_empty()
                || (d % QK_K) != 0
                || (ff % QK_K) != 0
                || !man.layers.iter().all(|lm| {
                    lm.ffn_gate_exps.ggml_type == GgmlType::Q2_K
                        && lm.ffn_up_exps.ggml_type == GgmlType::Q2_K
                        && lm.ffn_down_exps.ggml_type == GgmlType::Q2_K
                })
            {
                return None;
            }
            let (first_file, _, _) = gguf.tensor_file_loc(&man.fc.name)?;
            let file_len = first_file.metadata().ok()?.len();

            let mut non_moe_names: Vec<String> = Vec::with_capacity(man.layers.len() * 21 + 6);
            let mut non_moe_vecs: Vec<Vec<u8>> = Vec::with_capacity(man.layers.len() * 21 + 6);
            let mut non_moe_slices: Vec<NonMoeSlice> =
                Vec::with_capacity(man.layers.len() * 21 + 6);
            let mut moe_slices: Vec<MoeSlice> =
                Vec::with_capacity(man.layers.len() * 3 * n_expert);

            let mut push_non_moe = |tname: &str| -> Option<()> {
                let (file, file_off, nbytes) = gguf.tensor_file_loc(tname)?;
                if !core::ptr::eq(file, first_file)
                    || file_off.checked_add(nbytes as u64)? > file_len
                {
                    return None;
                }
                let idx = non_moe_names.len();
                non_moe_names.push(tname.to_string());
                non_moe_vecs.push(vec![0u8; nbytes]);
                if nbytes > 0 {
                    non_moe_slices.push(NonMoeSlice {
                        file_off,
                        nbytes,
                        idx,
                    });
                }
                Some(())
            };

            push_non_moe(&man.fc.name)?;
            push_non_moe(&man.enc_output_norm.name)?;
            push_non_moe(&man.output_norm.name)?;
            push_non_moe(&man.conf_proj.name)?;
            push_non_moe(&man.markov_w1.name)?;
            push_non_moe(&man.markov_w2.name)?;

            for lm in &man.layers {
                let non_moe_specs = [
                    &lm.attn_norm.name,
                    &lm.attn_sinks.name,
                    &lm.wq_a.name,
                    &lm.attn_q_a_norm.name,
                    &lm.wq_b.name,
                    &lm.wkv.name,
                    &lm.attn_kv_a_norm.name,
                    &lm.wo_a.name,
                    &lm.wo_b.name,
                    &lm.hc_attn_fn.name,
                    &lm.hc_attn_base.name,
                    &lm.hc_attn_scale.name,
                    &lm.hc_ffn_fn.name,
                    &lm.hc_ffn_base.name,
                    &lm.hc_ffn_scale.name,
                    &lm.ffn_norm.name,
                    &lm.ffn_gate_inp.name,
                    &lm.exp_probs_b.name,
                    &lm.ffn_gate_shexp.name,
                    &lm.ffn_up_shexp.name,
                    &lm.ffn_down_shexp.name,
                ];
                for tname in non_moe_specs {
                    push_non_moe(tname)?;
                }
            }
            drop(push_non_moe);

            let mut max_moe_bytes = 0usize;
            let mut total_moe_experts = 0usize;
            for (il, lm) in man.layers.iter().enumerate() {
                let moe_specs = [
                    (0u8, &lm.ffn_gate_exps.name),
                    (1u8, &lm.ffn_up_exps.name),
                    (2u8, &lm.ffn_down_exps.name),
                ];
                for (kind, tname) in moe_specs {
                    let (file, file_off, nbytes) = gguf.tensor_file_loc(tname)?;
                    if !core::ptr::eq(file, first_file)
                        || nbytes == 0
                        || (nbytes % n_expert) != 0
                        || file_off.checked_add(nbytes as u64)? > file_len
                    {
                        return None;
                    }
                    let mat_b = nbytes / n_expert;
                    if mat_b > max_moe_bytes {
                        max_moe_bytes = mat_b;
                    }
                    for eid in 0..n_expert {
                        moe_slices.push(MoeSlice {
                            file_off: file_off + (eid * mat_b) as u64,
                            nbytes: mat_b,
                            il,
                            kind,
                            eid,
                        });
                        total_moe_experts += 1;
                    }
                }
            }
            (
                man.layers.len(),
                n_expert,
                d,
                ff,
                non_moe_names,
                non_moe_vecs,
                non_moe_slices,
                moe_slices,
                max_moe_bytes,
                total_moe_experts,
            )
        };

        if non_moe_slices.is_empty() || moe_slices.is_empty() || max_moe_bytes == 0 {
            return None;
        }
        non_moe_slices.sort_unstable_by_key(|s| s.file_off);
        moe_slices.sort_unstable_by_key(|s| s.file_off);
        let non_moe_max_end = non_moe_slices.iter().map(|s| s.end()).max().unwrap_or(0);
        let moe_max_end = moe_slices.iter().map(|s| s.end()).max().unwrap_or(0);

        let (mut file, mut use_direct) = if LINUX_O_DIRECT != 0 {
            match std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(LINUX_O_DIRECT)
                .open(gguf_path)
            {
                Ok(f) => (f, true),
                Err(_) => {
                    let f = std::fs::File::open(gguf_path).ok()?;
                    fadvise_sequential_file(&f, 0, moe_max_end.max(non_moe_max_end) as usize);
                    (f, false)
                }
            }
        } else {
            let f = std::fs::File::open(gguf_path).ok()?;
            fadvise_sequential_file(&f, 0, moe_max_end.max(non_moe_max_end) as usize);
            (f, false)
        };

        let mut phase1_buf = AlignedDirectBuf::new(CHUNK_BYTES);
        let mut non_moe_filled = vec![0usize; non_moe_vecs.len()];
        {
            let mut cur_idx = 0usize;
            let mut first_active = 0usize;
            let mut pos = non_moe_slices[0].file_off & !(DIRECT_ALIGN as u64 - 1);
            while pos < non_moe_max_end {
                if cancel.load(Ordering::Relaxed) {
                    return None;
                }
                while cur_idx < non_moe_slices.len() && non_moe_slices[cur_idx].end() <= pos {
                    cur_idx += 1;
                }
                if cur_idx >= non_moe_slices.len() {
                    break;
                }
                if non_moe_slices[cur_idx].file_off > pos + GAP_SEEK_BYTES
                    || (use_direct && (pos & (DIRECT_ALIGN as u64 - 1)) != 0)
                {
                    pos = non_moe_slices[cur_idx].file_off & !(DIRECT_ALIGN as u64 - 1);
                }
                let mut run_k = cur_idx;
                let mut run_end = non_moe_slices[run_k].end();
                while run_k + 1 < non_moe_slices.len()
                    && non_moe_slices[run_k + 1].file_off <= run_end + GAP_SEEK_BYTES
                {
                    run_k += 1;
                    run_end = run_end.max(non_moe_slices[run_k].end());
                }
                let want = ((run_end - pos) as usize).min(CHUNK_BYTES);
                let req = if use_direct {
                    ((want + DIRECT_ALIGN - 1) & !(DIRECT_ALIGN - 1)).min(CHUNK_BYTES)
                } else {
                    want
                };
                let mut got = 0usize;
                while got < want {
                    let target = if use_direct { req } else { want };
                    let dst = &mut phase1_buf.as_mut_slice(target)[got..];
                    match file.read_at(dst, pos + got as u64) {
                        Ok(0) => break,
                        Ok(n) => got += n,
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) if use_direct && got == 0 => {
                            let fb = std::fs::File::open(gguf_path).ok()?;
                            fadvise_sequential_file(&fb, pos, (non_moe_max_end - pos) as usize);
                            file = fb;
                            use_direct = false;
                        }
                        Err(_) => return None,
                    }
                }
                if got < want {
                    return None;
                }
                if !use_direct {
                    fadvise_dontneed_file(&file, pos, got);
                }
                let chunk_pos = pos;
                let chunk_end = pos + got as u64;
                let data = phase1_buf.as_slice(got);
                while first_active < non_moe_slices.len()
                    && non_moe_slices[first_active].end() <= chunk_pos
                {
                    first_active += 1;
                }
                let mut sj = first_active;
                while sj < non_moe_slices.len() && non_moe_slices[sj].file_off < chunk_end {
                    let s = non_moe_slices[sj];
                    if s.end() > chunk_pos {
                        let ov_lo = s.file_off.max(chunk_pos);
                        let ov_hi = s.end().min(chunk_end);
                        let src_off = (ov_lo - chunk_pos) as usize;
                        let dst_off = (ov_lo - s.file_off) as usize;
                        let copy_len = (ov_hi - ov_lo) as usize;
                        non_moe_vecs[s.idx][dst_off..dst_off + copy_len]
                            .copy_from_slice(&data[src_off..src_off + copy_len]);
                        non_moe_filled[s.idx] += copy_len;
                    }
                    sj += 1;
                }
                pos = chunk_end;
            }
        }
        if non_moe_filled
            .iter()
            .zip(non_moe_vecs.iter())
            .any(|(&f, v)| f != v.len())
        {
            return None;
        }
        let mut non_moe: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for (name, vec) in non_moe_names.into_iter().zip(non_moe_vecs.into_iter()) {
            non_moe.insert(name, vec);
        }
        if non_moe_tx
            .send(Some(DsparkPreloadNonMoe {
                non_moe,
                markov_w1_warm: true,
            }))
            .is_err()
        {
            return None;
        }

        if cancel.load(Ordering::Relaxed) {
            return None;
        }

        let nb_d = d / QK_K;
        let nb_ff = ff / QK_K;
        let gate_r4_bytes = q2_k_r4_matrix_bytes(ff, nb_d);
        let up_r4_bytes = q2_k_r4_matrix_bytes(ff, nb_d);
        let down_r4_bytes = q2_k_r4_matrix_bytes(d, nb_ff);
        let ng_ff = r4_n_groups(ff);
        let ng_d = r4_n_groups(d);

        let arena = ThpArena::new();
        let total_exps = n_layers * n_expert;
        let mut ptrs = Vec::with_capacity(total_exps);
        for _ in 0..total_exps {
            let g = arena.alloc_aligned64(gate_r4_bytes) as *const BlockQ2KR4;
            let u = arena.alloc_aligned64(up_r4_bytes) as *const BlockQ2KR4;
            let dn = arena.alloc_aligned64(down_r4_bytes) as *const BlockQ2KR4;
            ptrs.push(DsparkR4ExpertPtrs {
                gate_ptr: g,
                up_ptr: u,
                down_ptr: dn,
            });
        }
        arena.finalize_hugepages();

        #[derive(Clone, Copy)]
        struct MoeTask {
            data_ptr: usize,
            nbytes: usize,
            il: usize,
            kind: u8,
            eid: usize,
        }

        let (work_tx, work_rx) = mpsc::sync_channel::<(u64, usize, AlignedDirectBuf)>(RING_BUFS);
        let (free_tx, free_rx) = mpsc::sync_channel::<AlignedDirectBuf>(RING_BUFS);
        let _ = free_tx.send(phase1_buf);
        for _ in 1..RING_BUFS {
            let _ = free_tx.send(AlignedDirectBuf::new(CHUNK_BYTES));
        }

        let ok = AtomicBool::new(true);
        let slices_ref: &[MoeSlice] = &moe_slices;
        let ptrs_ref: &[DsparkR4ExpertPtrs] = &ptrs;
        let mut repacked_experts = 0usize;

        std::thread::scope(|scope| {
            let ok_r = &ok;
            scope.spawn(move || {
                let mut cur_idx = 0usize;
                let mut pos = slices_ref[0].file_off & !(DIRECT_ALIGN as u64 - 1);
                while pos < moe_max_end {
                    if !ok_r.load(Ordering::Relaxed) || cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    while cur_idx < slices_ref.len() && slices_ref[cur_idx].end() <= pos {
                        cur_idx += 1;
                    }
                    if cur_idx >= slices_ref.len() {
                        break;
                    }
                    if slices_ref[cur_idx].file_off > pos + GAP_SEEK_BYTES
                        || (use_direct && (pos & (DIRECT_ALIGN as u64 - 1)) != 0)
                    {
                        pos = slices_ref[cur_idx].file_off & !(DIRECT_ALIGN as u64 - 1);
                    }
                    let Ok(mut buf) = free_rx.recv() else {
                        return;
                    };
                    let mut run_k = cur_idx;
                    let mut run_end = slices_ref[run_k].end();
                    while run_k + 1 < slices_ref.len()
                        && slices_ref[run_k + 1].file_off <= run_end + GAP_SEEK_BYTES
                    {
                        run_k += 1;
                        run_end = run_end.max(slices_ref[run_k].end());
                    }
                    let want = ((run_end - pos) as usize).min(CHUNK_BYTES);
                    let req = if use_direct {
                        ((want + DIRECT_ALIGN - 1) & !(DIRECT_ALIGN - 1)).min(CHUNK_BYTES)
                    } else {
                        want
                    };
                    let mut got = 0usize;
                    while got < want {
                        let target = if use_direct { req } else { want };
                        let dst = &mut buf.as_mut_slice(target)[got..];
                        match file.read_at(dst, pos + got as u64) {
                            Ok(0) => break,
                            Ok(n) => got += n,
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                            Err(_) if use_direct && got == 0 => {
                                let Ok(fb) = std::fs::File::open(gguf_path) else {
                                    ok_r.store(false, Ordering::Relaxed);
                                    return;
                                };
                                fadvise_sequential_file(&fb, pos, (moe_max_end - pos) as usize);
                                file = fb;
                                use_direct = false;
                            }
                            Err(_) => {
                                ok_r.store(false, Ordering::Relaxed);
                                return;
                            }
                        }
                    }
                    if got < want {
                        ok_r.store(false, Ordering::Relaxed);
                        return;
                    }
                    if !use_direct {
                        fadvise_dontneed_file(&file, pos, got);
                    }
                    if work_tx.send((pos, got, buf)).is_err() {
                        return;
                    }
                    pos += got as u64;
                }
            });

            let (done_tx, done_rx) = mpsc::sync_channel::<()>(N_WORKERS);
            let mut worker_txs: Vec<mpsc::SyncSender<Vec<MoeTask>>> = Vec::with_capacity(N_WORKERS);
            for _ in 0..N_WORKERS {
                let (tx, rx) = mpsc::sync_channel::<Vec<MoeTask>>(1);
                let dtx = done_tx.clone();
                scope.spawn(move || {
                    while let Ok(jobs) = rx.recv() {
                        for job in jobs {
                            let ptr = ptrs_ref[job.il * n_expert + job.eid];
                            // SAFETY: job.data_ptr points into live chunk buffer while consumer waits on done_rx and ptr targets disjoint ThpArena slots.
                            unsafe {
                                let src = core::slice::from_raw_parts(
                                    job.data_ptr as *const u8,
                                    job.nbytes,
                                );
                                match job.kind {
                                    0 => repack_q2_k_r4_range(src, ff, nb_d, ptr.gate_ptr as *mut BlockQ2KR4, 0, ng_ff),
                                    1 => repack_q2_k_r4_range(src, ff, nb_d, ptr.up_ptr as *mut BlockQ2KR4, 0, ng_ff),
                                    _ => repack_q2_k_r4_range(src, d, nb_ff, ptr.down_ptr as *mut BlockQ2KR4, 0, ng_d),
                                }
                            }
                        }
                        let _ = dtx.send(());
                    }
                });
                worker_txs.push(tx);
            }
            drop(done_tx);

            let mut first_active = 0usize;
            let mut carry_buf = vec![0u8; max_moe_bytes];
            let mut carry_state: Option<(usize, usize)> = None;
            let mut complete_moe: Vec<MoeTask> = Vec::with_capacity(16);

            while let Ok((chunk_pos, chunk_len, buf)) = work_rx.recv() {
                if cancel.load(Ordering::Relaxed) {
                    let _ = free_tx.send(buf);
                    break;
                }
                let chunk_end = chunk_pos + chunk_len as u64;
                let data = buf.as_slice(chunk_len);
                while first_active < slices_ref.len() && slices_ref[first_active].end() <= chunk_pos {
                    first_active += 1;
                }
                complete_moe.clear();

                let mut si = first_active;
                while si < slices_ref.len() && slices_ref[si].file_off < chunk_end {
                    let s = slices_ref[si];
                    if s.end() > chunk_pos && s.file_off >= chunk_pos && s.end() <= chunk_end {
                        let off = (s.file_off - chunk_pos) as usize;
                        complete_moe.push(MoeTask {
                            data_ptr: data.as_ptr() as usize + off,
                            nbytes: s.nbytes,
                            il: s.il,
                            kind: s.kind,
                            eid: s.eid,
                        });
                    }
                    si += 1;
                }

                let mut dispatched = 0usize;
                if !complete_moe.is_empty() {
                    let per_w = (complete_moe.len() + N_WORKERS - 1) / N_WORKERS;
                    for (wi, tx) in worker_txs.iter().enumerate() {
                        let lo = wi * per_w;
                        let hi = (lo + per_w).min(complete_moe.len());
                        if lo < hi {
                            let _ = tx.send(complete_moe[lo..hi].to_vec());
                            dispatched += 1;
                        }
                    }
                }

                let mut sj = first_active;
                while sj < slices_ref.len() && slices_ref[sj].file_off < chunk_end {
                    let s = slices_ref[sj];
                    if s.end() > chunk_pos && (s.file_off < chunk_pos || s.end() > chunk_end) {
                        let ov_lo = s.file_off.max(chunk_pos);
                        let ov_hi = s.end().min(chunk_end);
                        let src_off = (ov_lo - chunk_pos) as usize;
                        let dst_off = (ov_lo - s.file_off) as usize;
                        let copy_len = (ov_hi - ov_lo) as usize;
                        let filled = match carry_state {
                            Some((prev_si, f)) if prev_si == sj => f + copy_len,
                            _ => copy_len,
                        };
                        carry_buf[dst_off..dst_off + copy_len]
                            .copy_from_slice(&data[src_off..src_off + copy_len]);
                        if filled == s.nbytes {
                            let ptr = ptrs_ref[s.il * n_expert + s.eid];
                            // SAFETY: carry_buf holds full s.nbytes expert slice and ptr targets disjoint ThpArena slot.
                            unsafe {
                                let src = &carry_buf[..s.nbytes];
                                match s.kind {
                                    0 => repack_q2_k_r4_range(src, ff, nb_d, ptr.gate_ptr as *mut BlockQ2KR4, 0, ng_ff),
                                    1 => repack_q2_k_r4_range(src, ff, nb_d, ptr.up_ptr as *mut BlockQ2KR4, 0, ng_ff),
                                    _ => repack_q2_k_r4_range(src, d, nb_ff, ptr.down_ptr as *mut BlockQ2KR4, 0, ng_d),
                                }
                            }
                            repacked_experts += 1;
                            carry_state = None;
                        } else {
                            carry_state = Some((sj, filled));
                        }
                    }
                    sj += 1;
                }

                for _ in 0..dispatched {
                    let _ = done_rx.recv();
                }
                repacked_experts += complete_moe.len();
                let _ = free_tx.send(buf);
            }
            drop(work_rx);
            drop(free_tx);
            drop(worker_txs);
        });

        if !ok.load(Ordering::Relaxed)
            || cancel.load(Ordering::Relaxed)
            || repacked_experts != total_moe_experts
        {
            return None;
        }

        arena.finalize_hugepages();
        let total_bytes = arena.allocated_bytes();
        let r4 = Self {
            _arena: arena,
            n_expert,
            ptrs,
            total_bytes,
        };
        Some((r4, t0.elapsed().as_millis() as u64))
    }

    #[inline]
    fn get(&self, il: usize, eid: usize) -> DsparkR4ExpertPtrs {
        debug_assert!(eid < self.n_expert);
        unsafe { *self.ptrs.get_unchecked(il * self.n_expert + eid) }
    }
}

pub(crate) struct DsparkPreloadNonMoe {
    pub(crate) non_moe: std::collections::BTreeMap<String, Vec<u8>>,
    pub(crate) markov_w1_warm: bool,
}

pub(crate) struct DsparkPreloadAsyncR4 {
    started_at: Instant,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ready: std::sync::Arc<std::sync::atomic::AtomicBool>,
    done_sig: std::sync::Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    join: Option<std::thread::JoinHandle<Option<(DsparkQ2KR4Cache, u64)>>>,
}

impl DsparkPreloadAsyncR4 {
    #[inline]
    fn is_ready(&self) -> bool {
        self.ready.load(std::sync::atomic::Ordering::Acquire)
    }

    fn wait_until(&self, deadline: Instant) -> bool {
        if self.is_ready() {
            return true;
        }
        let (mu, cv) = &*self.done_sig;
        let mut done = mu.lock().unwrap();
        while !*done {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let (g, res) = cv
                .wait_timeout(done, deadline.saturating_duration_since(now))
                .unwrap();
            done = g;
            if res.timed_out() {
                break;
            }
        }
        self.is_ready()
    }

    fn join_cache(&mut self) -> Option<(DsparkQ2KR4Cache, u64)> {
        self.join.take().and_then(|j| j.join().ok().flatten())
    }
}

impl Drop for DsparkPreloadAsyncR4 {
    fn drop(&mut self) {
        self.cancel
            .store(true, std::sync::atomic::Ordering::Release);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

pub(crate) struct DsparkPreloadBundle {
    pub(crate) non_moe: std::collections::BTreeMap<String, Vec<u8>>,
    pub(crate) markov_w1_warm: bool,
    pub(crate) async_r4: DsparkPreloadAsyncR4,
}

pub(crate) struct DsparkPreloadHandle {
    gguf_path: std::path::PathBuf,
    started_at: Instant,
    non_moe_rx: Option<std::sync::mpsc::Receiver<Option<DsparkPreloadNonMoe>>>,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    r4_ready: std::sync::Arc<std::sync::atomic::AtomicBool>,
    done_sig: std::sync::Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    join: Option<std::thread::JoinHandle<Option<(DsparkQ2KR4Cache, u64)>>>,
}

impl DsparkPreloadHandle {
    pub(crate) fn take_for_path(mut self, gguf_path: &Path) -> Option<DsparkPreloadBundle> {
        if self.gguf_path != gguf_path {
            return None;
        }
        let nm = self.non_moe_rx.take()?.recv().ok()??;
        let async_r4 = DsparkPreloadAsyncR4 {
            started_at: self.started_at,
            cancel: std::sync::Arc::clone(&self.cancel),
            ready: std::sync::Arc::clone(&self.r4_ready),
            done_sig: std::sync::Arc::clone(&self.done_sig),
            join: self.join.take(),
        };
        Some(DsparkPreloadBundle {
            non_moe: nm.non_moe,
            markov_w1_warm: nm.markov_w1_warm,
            async_r4,
        })
    }
}

impl Drop for DsparkPreloadHandle {
    fn drop(&mut self) {
        if self.join.is_some() {
            self.cancel
                .store(true, std::sync::atomic::Ordering::Release);
            if let Some(j) = self.join.take() {
                let _ = j.join();
            }
        }
    }
}

#[cfg(target_os = "linux")]
struct DsparkPreadTask<'a> {
    file: &'a std::fs::File,
    file_off: u64,
    nbytes: usize,
    raw_ptr: usize,
    mat_bytes: usize,
    il: usize,
    kind: u8,
}

pub(crate) fn spawn_dspark_r4_preload(gguf_path: std::path::PathBuf) -> DsparkPreloadHandle {
    let started_at = Instant::now();
    let (non_moe_tx, non_moe_rx) = std::sync::mpsc::sync_channel::<Option<DsparkPreloadNonMoe>>(1);
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let r4_ready = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let done_sig = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let cancel_t = std::sync::Arc::clone(&cancel);
    let ready_t = std::sync::Arc::clone(&r4_ready);
    let sig_t = std::sync::Arc::clone(&done_sig);
    let path_t = gguf_path.clone();
    let join = std::thread::spawn(move || {
        #[cfg(target_os = "linux")]
        {
            DsparkQ2KR4Cache::build_bundle_two_phase(
                &path_t,
                non_moe_tx,
                &cancel_t,
                &ready_t,
                &sig_t,
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (path_t, cancel_t);
            let _ = non_moe_tx.send(None);
            ready_t.store(true, std::sync::atomic::Ordering::Release);
            let mut done = sig_t.0.lock().unwrap();
            *done = true;
            sig_t.1.notify_all();
            None
        }
    });
    DsparkPreloadHandle {
        gguf_path,
        started_at,
        non_moe_rx: Some(non_moe_rx),
        cancel,
        r4_ready,
        done_sig,
        join: Some(join),
    }
}

#[derive(Clone, Copy)]
struct DsparkExpertGroup {
    eid: usize,
    m: usize,
    pair_off: usize,
    pairs: [(usize, f32); 8],
}

struct DsparkCpuMoeScratch {
    q8_toks: Vec<BlockQ8K>,
    q8_packed_x: Vec<BlockQ8K>,
    q8_packed_mid: Vec<BlockQ8K>,
    mid_f32: Vec<f32>,
    gu_blk_done: Vec<std::sync::atomic::AtomicU8>,
    groups: Vec<DsparkExpertGroup>,
}

impl DsparkCpuMoeScratch {
    fn new(max_b: usize, top_k: usize, d: usize, ff: usize) -> Self {
        let nb_d = d / QK_K;
        let nb_ff = ff / QK_K;
        let max_pairs = max_b * top_k;
        let mut gu_blk_done = Vec::with_capacity(max_pairs * nb_ff);
        for _ in 0..max_pairs * nb_ff {
            gu_blk_done.push(std::sync::atomic::AtomicU8::new(0));
        }
        Self {
            q8_toks: vec![BlockQ8K::default(); max_b * nb_d],
            q8_packed_x: vec![BlockQ8K::default(); max_pairs * nb_d],
            q8_packed_mid: vec![BlockQ8K::default(); max_pairs * nb_ff],
            mid_f32: vec![0.0f32; max_pairs * ff],
            gu_blk_done,
            groups: Vec::with_capacity(max_pairs),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_dspark_layer_q2_k_r4_moe(
    pool: &Dsv41CpuPool,
    il: usize,
    b: usize,
    d: usize,
    ff: usize,
    top_k_exp: usize,
    clamp_exp: f32,
    host_cur: &[f32],
    host_ids: &[u32],
    host_wts: &[f32],
    r4_cache: &DsparkQ2KR4Cache,
    scratch: &mut DsparkCpuMoeScratch,
    out_acc: &mut [f32],
) -> usize {
    let nb_d = d / QK_K;
    let nb_ff = ff / QK_K;
    debug_assert!(b <= 8 && ff % QK_K == 0 && d % 4 == 0);

    for t in 0..b {
        quantize_row_q8_k(
            &host_cur[t * d..(t + 1) * d],
            &mut scratch.q8_toks[t * nb_d..(t + 1) * nb_d],
        );
    }

    scratch.groups.clear();
    for t in 0..b {
        for k in 0..top_k_exp {
            let e = host_ids[t * top_k_exp + k] as usize;
            let w = host_wts[t * top_k_exp + k];
            if let Some(g) = scratch.groups.iter_mut().find(|g| g.eid == e) {
                if g.m < 8 {
                    g.pairs[g.m] = (t, w);
                    g.m += 1;
                }
            } else {
                let mut pairs = [(0usize, 0.0f32); 8];
                pairs[0] = (t, w);
                scratch.groups.push(DsparkExpertGroup {
                    eid: e,
                    m: 1,
                    pair_off: 0,
                    pairs,
                });
            }
        }
    }
    let n_groups = scratch.groups.len();
    if n_groups == 0 {
        out_acc[..b * d].fill(0.0);
        return 0;
    }

    scratch.groups.sort_unstable_by(|a, b| b.m.cmp(&a.m));

    let mut total_pairs = 0usize;
    for g in &mut scratch.groups {
        g.pair_off = total_pairs;
        total_pairs += g.m;
    }
    if total_pairs * nb_d > scratch.q8_packed_x.len() {
        scratch.q8_packed_x.resize(total_pairs * nb_d, BlockQ8K::default());
    }
    if total_pairs * nb_ff > scratch.q8_packed_mid.len() {
        scratch.q8_packed_mid.resize(total_pairs * nb_ff, BlockQ8K::default());
    }
    if total_pairs * ff > scratch.mid_f32.len() {
        scratch.mid_f32.resize(total_pairs * ff, 0.0);
    }
    let need_done = n_groups * nb_ff;
    if need_done > scratch.gu_blk_done.len() {
        scratch
            .gu_blk_done
            .resize_with(need_done, || std::sync::atomic::AtomicU8::new(0));
    }
    for a in &scratch.gu_blk_done[..need_done] {
        a.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    let mut r4_ptrs = [DsparkR4ExpertPtrs {
        gate_ptr: core::ptr::null(),
        up_ptr: core::ptr::null(),
        down_ptr: core::ptr::null(),
    }; 24];
    let mut r4_ptrs_dyn: Vec<DsparkR4ExpertPtrs> = Vec::new();
    let r4_slice: &[DsparkR4ExpertPtrs] = if n_groups <= 24 {
        for (gi, g) in scratch.groups.iter().enumerate() {
            r4_ptrs[gi] = r4_cache.get(il, g.eid);
            if g.m > 1 {
                let dst_off = g.pair_off * nb_d;
                for mi in 0..g.m {
                    let tok = g.pairs[mi].0;
                    for i in 0..nb_d {
                        scratch.q8_packed_x[dst_off + i * g.m + mi] = scratch.q8_toks[tok * nb_d + i];
                    }
                }
            }
        }
        &r4_ptrs[..n_groups]
    } else {
        r4_ptrs_dyn.reserve(n_groups);
        for g in &scratch.groups {
            r4_ptrs_dyn.push(r4_cache.get(il, g.eid));
            if g.m > 1 {
                let dst_off = g.pair_off * nb_d;
                for mi in 0..g.m {
                    let tok = g.pairs[mi].0;
                    for i in 0..nb_d {
                        scratch.q8_packed_x[dst_off + i * g.m + mi] = scratch.q8_toks[tok * nb_d + i];
                    }
                }
            }
        }
        &r4_ptrs_dyn
    };

    const CHUNK_GU: usize = 64;
    const SUBS_PER_BLK: usize = QK_K / CHUNK_GU;
    struct R4GuCtx<'a> {
        groups: &'a [DsparkExpertGroup],
        r4_ptrs: &'a [DsparkR4ExpertPtrs],
        ff: usize,
        nb_d: usize,
        nb_ff: usize,
        clamp: f32,
        q8_toks_ptr: usize,
        q8_packed_x_ptr: usize,
        mid_f32_ptr: usize,
        q8_packed_mid_ptr: usize,
        gu_blk_done: &'a [std::sync::atomic::AtomicU8],
    }
    let gu_ctx = R4GuCtx {
        groups: &scratch.groups,
        r4_ptrs: r4_slice,
        ff,
        nb_d,
        nb_ff,
        clamp: clamp_exp,
        q8_toks_ptr: scratch.q8_toks.as_ptr() as usize,
        q8_packed_x_ptr: scratch.q8_packed_x.as_ptr() as usize,
        mid_f32_ptr: scratch.mid_f32.as_mut_ptr() as usize,
        q8_packed_mid_ptr: scratch.q8_packed_mid.as_mut_ptr() as usize,
        gu_blk_done: &scratch.gu_blk_done[..need_done],
    };
    pool.parallel_for(n_groups * nb_ff * SUBS_PER_BLK, &gu_ctx, |c, item| {
        let sub_per_grp = c.nb_ff * SUBS_PER_BLK;
        let gi = item / sub_per_grp;
        let rem = item - gi * sub_per_grp;
        let blk = rem / SUBS_PER_BLK;
        let sub = rem - blk * SUBS_PER_BLK;
        let g = &c.groups[gi];
        let rp = c.r4_ptrs[gi];
        let r0 = blk * QK_K + sub * CHUNK_GU;
        let r1 = r0 + CHUNK_GU;
        // SAFETY: each (gi, blk, sub) owns disjoint [r0..r1) mid_f32 slices; the final sub synchronizes via AcqRel before quantizing the 256-row block.
        unsafe {
            let x_packed = if g.m == 1 {
                (c.q8_toks_ptr as *const BlockQ8K).add(g.pairs[0].0 * c.nb_d)
            } else {
                (c.q8_packed_x_ptr as *const BlockQ8K).add(g.pair_off * c.nb_d)
            };
            let mut g_tmp_u = core::mem::MaybeUninit::<[f32; 8 * CHUNK_GU]>::uninit();
            let mut u_tmp_u = core::mem::MaybeUninit::<[f32; 8 * CHUNK_GU]>::uninit();
            let g_ptr = g_tmp_u.as_mut_ptr() as *mut f32;
            let u_ptr = u_tmp_u.as_mut_ptr() as *mut f32;
            matmul_q2_k_r4_packed_slice(
                rp.gate_ptr,
                c.nb_d,
                r0,
                r1,
                x_packed,
                g.m,
                g_ptr,
                CHUNK_GU,
            );
            matmul_q2_k_r4_packed_slice(
                rp.up_ptr,
                c.nb_d,
                r0,
                r1,
                x_packed,
                g.m,
                u_ptr,
                CHUNK_GU,
            );

            let g_tmp = core::slice::from_raw_parts_mut(g_ptr, g.m * CHUNK_GU);
            let u_tmp = core::slice::from_raw_parts(u_ptr, g.m * CHUNK_GU);
            let mid_f32 = c.mid_f32_ptr as *mut f32;
            for mi in 0..g.m {
                let g_sl = &mut g_tmp[mi * CHUNK_GU..(mi + 1) * CHUNK_GU];
                let u_sl = &u_tmp[mi * CHUNK_GU..(mi + 1) * CHUNK_GU];
                swiglu_clamp_inplace(g_sl, u_sl, c.clamp);
                core::ptr::copy_nonoverlapping(
                    g_sl.as_ptr(),
                    mid_f32.add((g.pair_off + mi) * c.ff + r0),
                    CHUNK_GU,
                );
            }
            if c.gu_blk_done[gi * c.nb_ff + blk]
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
                == (SUBS_PER_BLK as u8 - 1)
            {
                let mid_base = (c.q8_packed_mid_ptr as *mut BlockQ8K)
                    .add(g.pair_off * c.nb_ff + blk * g.m);
                let blk_r0 = blk * QK_K;
                for mi in 0..g.m {
                    let row_sl = core::slice::from_raw_parts(
                        mid_f32.add((g.pair_off + mi) * c.ff + blk_r0),
                        QK_K,
                    );
                    let q_dst = &mut *mid_base.add(mi);
                    quantize_row_q8_k(row_sl, core::slice::from_mut(q_dst));
                }
            }
        }
    });

    const MAX_DN_CHUNK: usize = 128;
    const TARGET_DN_CHUNKS: usize = 48;
    let ng_d = (d / 4).max(1);
    let min_chunks = (d + MAX_DN_CHUNK - 1) / MAX_DN_CHUNK;
    let n_dn_chunks = min_chunks.max(TARGET_DN_CHUNKS).min(ng_d);
    let base_rg = ng_d / n_dn_chunks;
    let extra_rg = ng_d % n_dn_chunks;
    struct R4DnCtx<'a> {
        groups: &'a [DsparkExpertGroup],
        r4_ptrs: &'a [DsparkR4ExpertPtrs],
        b: usize,
        d: usize,
        nb_ff: usize,
        base_rg: usize,
        extra_rg: usize,
        q8_packed_mid_ptr: usize,
        out_ptr: usize,
    }
    let dn_ctx = R4DnCtx {
        groups: &scratch.groups,
        r4_ptrs: r4_slice,
        b,
        d,
        nb_ff,
        base_rg,
        extra_rg,
        q8_packed_mid_ptr: scratch.q8_packed_mid.as_ptr() as usize,
        out_ptr: out_acc.as_mut_ptr() as usize,
    };
    pool.parallel_for(n_dn_chunks, &dn_ctx, |c, ci| {
        let rg0 = ci * c.base_rg + ci.min(c.extra_rg);
        let rg1 = rg0 + c.base_rg + usize::from(ci < c.extra_rg);
        let r0 = rg0 * 4;
        let r1 = (rg1 * 4).min(c.d);
        let len = r1 - r0;
        let mut acc_u = core::mem::MaybeUninit::<[[f32; MAX_DN_CHUNK]; 8]>::uninit();
        let mut tmp_u = core::mem::MaybeUninit::<[f32; 8 * MAX_DN_CHUNK]>::uninit();
        let acc_base = acc_u.as_mut_ptr() as *mut f32;
        let tmp_ptr = tmp_u.as_mut_ptr() as *mut f32;
        // SAFETY: each chunk owns disjoint [r0..r1) rows across out_acc, zeros acc rows 0..c.b before accumulate, and reads immutable R4/mid_packed slices.
        unsafe {
            for t in 0..c.b {
                core::ptr::write_bytes(acc_base.add(t * MAX_DN_CHUNK), 0, len);
            }
            for (gi, g) in c.groups.iter().enumerate() {
                if gi + 1 < c.groups.len() {
                    #[cfg(target_arch = "x86_64")]
                    {
                        let nxt = c.r4_ptrs[gi + 1].down_ptr.add(rg0 * c.nb_ff) as *const i8;
                        core::arch::x86_64::_mm_prefetch(nxt, core::arch::x86_64::_MM_HINT_T0);
                        core::arch::x86_64::_mm_prefetch(nxt.add(64), core::arch::x86_64::_MM_HINT_T0);
                        core::arch::x86_64::_mm_prefetch(nxt.add(128), core::arch::x86_64::_MM_HINT_T0);
                        core::arch::x86_64::_mm_prefetch(nxt.add(192), core::arch::x86_64::_MM_HINT_T0);
                    }
                }
                let rp = c.r4_ptrs[gi];
                let mid_packed = (c.q8_packed_mid_ptr as *const BlockQ8K).add(g.pair_off * c.nb_ff);
                matmul_q2_k_r4_packed_slice(
                    rp.down_ptr,
                    c.nb_ff,
                    r0,
                    r1,
                    mid_packed,
                    g.m,
                    tmp_ptr,
                    MAX_DN_CHUNK,
                );
                for mi in 0..g.m {
                    let (tok, w) = g.pairs[mi];
                    fmadd_scaled_f32(
                        acc_base.add(tok * MAX_DN_CHUNK),
                        tmp_ptr.add(mi * MAX_DN_CHUNK),
                        w,
                        len,
                    );
                }
            }
            let out_p = c.out_ptr as *mut f32;
            for t in 0..c.b {
                core::ptr::copy_nonoverlapping(
                    acc_base.add(t * MAX_DN_CHUNK),
                    out_p.add(t * c.d + r0),
                    len,
                );
            }
        }
    });

    n_groups
}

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

#[allow(clippy::too_many_arguments)]
pub fn eval_dspark_q2_k_layer_raw_and_r4(
    d: usize,
    ff: usize,
    n_exp: usize,
    b: usize,
    top_k: usize,
    clamp: f32,
    gate_all: &[u8],
    up_all: &[u8],
    down_all: &[u8],
    host_cur: &[f32],
    host_ids: &[u32],
    host_wts: &[f32],
    pool: &Dsv41CpuPool,
) -> Result<(usize, Vec<f32>, Vec<f32>), String> {
    if d == 0 || ff == 0 || d % QK_K != 0 || ff % QK_K != 0 || n_exp == 0 || b == 0 || b > 8 || top_k == 0 {
        return Err(format!(
            "invalid DSpark Q2_K layer dims d={d} ff={ff} n_exp={n_exp} b={b} top_k={top_k}"
        ));
    }
    let nb_d = d / QK_K;
    let nb_ff = ff / QK_K;
    let g_mat_bytes = ff * nb_d * BLOCK_Q2_K_BYTES;
    let d_mat_bytes = d * nb_ff * BLOCK_Q2_K_BYTES;
    if gate_all.len() < n_exp * g_mat_bytes
        || up_all.len() < n_exp * g_mat_bytes
        || down_all.len() < n_exp * d_mat_bytes
    {
        return Err(format!(
            "DSpark Q2_K weight buffer too small: gate={}/{} up={}/{} down={}/{}",
            gate_all.len(),
            n_exp * g_mat_bytes,
            up_all.len(),
            n_exp * g_mat_bytes,
            down_all.len(),
            n_exp * d_mat_bytes
        ));
    }
    if host_cur.len() != b * d || host_ids.len() != b * top_k || host_wts.len() != b * top_k {
        return Err(format!(
            "DSpark Q2_K input mismatch: cur={} (exp {}), ids={} wts={} (exp {})",
            host_cur.len(),
            b * d,
            host_ids.len(),
            host_wts.len(),
            b * top_k
        ));
    }
    for &eid in host_ids {
        if (eid as usize) >= n_exp {
            return Err(format!("DSpark Q2_K expert id {eid} >= {n_exp}"));
        }
    }

    let routed = LayerMoERef {
        gate_ptr: gate_all.as_ptr(),
        gate_ty: GgmlType::Q2_K,
        gate_mat_bytes: g_mat_bytes,
        up_ptr: up_all.as_ptr(),
        up_ty: GgmlType::Q2_K,
        up_mat_bytes: g_mat_bytes,
        down_ptr: down_all.as_ptr(),
        down_ty: GgmlType::Q2_K,
        down_mat_bytes: d_mat_bytes,
    };
    let dummy_dev = DsparkDevTensor {
        buf_idx: 0,
        ty: GgmlType::F32,
        nbytes: 0,
        is_q8_0_soa: false,
    };
    let layer = DsparkDeviceLayer {
        attn_norm: dummy_dev,
        attn_sinks: dummy_dev,
        wq_a: dummy_dev,
        attn_q_a_norm: dummy_dev,
        wq_b: dummy_dev,
        wkv: dummy_dev,
        attn_kv_a_norm: dummy_dev,
        wo_a: dummy_dev,
        wo_b: dummy_dev,
        hc_attn_fn: dummy_dev,
        hc_attn_base: dummy_dev,
        hc_attn_scale: dummy_dev,
        hc_ffn_fn: dummy_dev,
        hc_ffn_base: dummy_dev,
        hc_ffn_scale: dummy_dev,
        ffn_norm: dummy_dev,
        ffn_gate_inp: dummy_dev,
        exp_probs_b: dummy_dev,
        ffn_gate_shexp: dummy_dev,
        ffn_up_shexp: dummy_dev,
        ffn_down_shexp: dummy_dev,
        routed_cpu: LayerMoERef {
            gate_ptr: routed.gate_ptr,
            gate_ty: routed.gate_ty,
            gate_mat_bytes: routed.gate_mat_bytes,
            up_ptr: routed.up_ptr,
            up_ty: routed.up_ty,
            up_mat_bytes: routed.up_mat_bytes,
            down_ptr: routed.down_ptr,
            down_ty: routed.down_ty,
            down_mat_bytes: routed.down_mat_bytes,
        },
    };
    let r4_cache = DsparkQ2KR4Cache::build_all(&[layer], n_exp, d, ff, pool, false, None)
        .ok_or_else(|| "failed building DsparkQ2KR4Cache".to_string())?;
    let mut scratch = DsparkCpuMoeScratch::new(b, top_k, d, ff);

    let mut q8_toks = vec![vec![BlockQ8K::default(); nb_d]; b];
    for t in 0..b {
        quantize_row_q8_k(&host_cur[t * d..(t + 1) * d], &mut q8_toks[t]);
    }
    let mut groups: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
    for t in 0..b {
        for k in 0..top_k {
            let e = host_ids[t * top_k + k] as usize;
            let w = host_wts[t * top_k + k];
            if let Some((_, list)) = groups.iter_mut().find(|(id, _)| *id == e) {
                list.push((t, w));
            } else {
                groups.push((e, vec![(t, w)]));
            }
        }
    }
    let mut out_raw = vec![0.0f32; b * d];
    eval_dspark_layer_q2_k_moe(pool, d, ff, &routed, clamp, &q8_toks, &groups, &mut out_raw)?;

    let mut out_r4 = vec![0.0f32; b * d];
    let uniq = eval_dspark_layer_q2_k_r4_moe(
        pool,
        0,
        b,
        d,
        ff,
        top_k,
        clamp,
        host_cur,
        host_ids,
        host_wts,
        &r4_cache,
        &mut scratch,
        &mut out_r4,
    );
    Ok((uniq, out_raw, out_r4))
}

#[inline]
fn div_ceil(a: usize, b: usize) -> u32 {
    ((a + b - 1) / b) as u32
}

pub fn dspark_prune_vocab_from_env() -> usize {
    Dsv41RuntimeConfig::from_env_or_default().dspark_prune_vocab
}

pub fn estimate_dspark_vram_reserve_mib(gguf_path: &Path, prune_vocab: usize) -> io::Result<usize> {
    let gguf = GgufModel::open(gguf_path)?;
    let cfg = Dspark1017Config::from_gguf(&gguf)?;
    let manifest = DsparkGgufManifest::from_gguf(&gguf, &cfg)?;

    let is_pruned = prune_vocab > 0 && prune_vocab < cfg.vocab_size;
    let eff_vocab = if is_pruned { prune_vocab } else { cfg.vocab_size };
    let mw2_row_b = manifest.markov_w2.ggml_type.nbytes(cfg.markov_rank)?;
    let mw2_eff_bytes = eff_vocab * mw2_row_b;
    let out_row_b = GgmlType::Q5_K.nbytes(cfg.n_embd)?;
    let out_eff_bytes = if is_pruned { eff_vocab * out_row_b } else { 0 };

    let dense_without_mw2 = manifest
        .vram_dense_bytes
        .saturating_sub(manifest.markov_w2.nbytes);
    let woa_f16_extra = if dspark_use_woa_f16() {
        manifest
            .layers
            .iter()
            .filter(|l| l.wo_a.ggml_type == GgmlType::Q8_0)
            .map(|l| (l.wo_a.nbytes / 34) * 30)
            .sum()
    } else {
        0
    };
    let total_bytes = dense_without_mw2
        + woa_f16_extra
        + mw2_eff_bytes
        + out_eff_bytes
        + DSPARK_KV_RING_BYTES
        + DSPARK_CAPTURE_MAX_M * DSPARK_MAIN_HIDDEN_DIM * 4
        + DSPARK_HISTORY_RING_SLOTS * DSPARK_NUM_LAYERS * DSV41_HEAD_DIM * 2
        + 16 * 1024 * 1024
        + 64 * 1024 * 1024;
    Ok((total_bytes + (1024 * 1024 - 1)) / (1024 * 1024))
}

pub fn dspark_vram_reserve_bytes_from_env() -> usize {
    let cfg = Dsv41RuntimeConfig::from_env_or_default();
    let Some(path) = cfg.dspark_gguf.as_deref() else {
        return 0;
    };
    match estimate_dspark_vram_reserve_mib(path, cfg.dspark_prune_vocab) {
        Ok(mib) => mib * 1024 * 1024,
        Err(_) => 800 * 1024 * 1024,
    }
}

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

#[derive(Clone, Debug)]
pub struct DsparkDraftToken {
    pub token_id: i32,
    pub raw_conf: f32,
    pub q_dist: Vec<(i32, f32)>,
}

#[derive(Clone, Debug, Default)]
pub struct DsparkBlockOutput {
    pub tokens: Vec<DsparkDraftToken>,
    pub raw_confs: Vec<f32>,
    pub low_roi_step: bool,
    pub draft_elapsed_ms: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DsparkProfileAccum {
    pub emb_us: u64,
    pub pre_attn_us: u64,
    pub attn_us: u64,
    pub post_attn_router_us: u64,
    pub shexp_launch_us: u64,
    pub cpu_moe_us: u64,
    pub moe_h2d_post_us: u64,
    pub collapse_us: u64,
    pub head_markov0_us: u64,
    pub markov_rest_us: u64,
    pub k0_pmin: u64,
    pub k0_step0_roi: u64,
    pub k0_post_k: u64,
    pub k_hist: [u64; 6],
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
    hc_pre_rms_norm_q8_1: CudaFunction,
    rms_norm_q8_1: CudaFunction,
    rope_dsv41_to_q8_1: CudaFunction,
    hc_post_inplace_pre_rms_norm_q8_1: CudaFunction,
    gemv_f32_f32: CudaFunction,
    gemv_f32_f32_splitk_rmsnorm_mt: CudaFunction,
    reduce_splitk_rmsnorm_hc_mix_mt: CudaFunction,
    quantize_q8_1: CudaFunction,
    f32_to_f16: CudaFunction,
    gemv_q5_k_q8_1: CudaFunction,
    gemv_q5_k_q8_1_mt_2rows: CudaFunction,
    gemv_q5_k_q8_1_m1_2rows_sk4: CudaFunction,
    grouped_gemv_q5_k_q8_1: CudaFunction,
    grouped_gemv_q5_k_q8_1_mt_2rows: CudaFunction,
    gemv_q8_0_q8_1: CudaFunction,
    gemv_q8_0_q8_1_splitk: CudaFunction,
    dequant_q8_0_soa_f16: CudaFunction,
    gemv_q8_0_soa_q8_1_mt: CudaFunction,
    gemv_q8_0_soa_q8_1_mt_2rows: CudaFunction,
    grouped_gemv_q8_0_soa_q8_1_mt: CudaFunction,
    grouped_gemv_q8_0_soa_q8_1_mt_2rows: CudaFunction,
    gemv_q8_0_soa_q8_1_m1_sk2: CudaFunction,
    gemv_q8_0_soa_q8_1_m1_2rows: CudaFunction,
    gemv_bf16_f32: CudaFunction,
    gemv_bf16_f32_vec: CudaFunction,
    swiglu_clamp: CudaFunction,
    add_inplace: CudaFunction,
    moe_route_fast: CudaFunction,
    kv_write_raw_f16: CudaFunction,
    dspark_attn_bidir_swa: CudaFunction,
    dspark_logits_max_f32: CudaFunction,
    dspark_logits_argmax_finalize: CudaFunction,
    dspark_logits_filter_cutoff: CudaFunction,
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
            hc_pre_rms_norm_q8_1: m.function("k_hc_pre_rms_norm_q8_1")?,
            rms_norm_q8_1: m.function("k_rms_norm_q8_1")?,
            rope_dsv41_to_q8_1: m.function("k_rope_dsv41_to_q8_1")?,
            hc_post_inplace_pre_rms_norm_q8_1: m.function("k_hc_post_inplace_pre_rms_norm_q8_1")?,
            gemv_f32_f32: m.function("k_gemv_f32_f32")?,
            gemv_f32_f32_splitk_rmsnorm_mt: m.function("k_gemv_f32_f32_splitk_rmsnorm_mt")?,
            reduce_splitk_rmsnorm_hc_mix_mt: m.function("k_reduce_splitk_rmsnorm_hc_mix_mt")?,
            quantize_q8_1: m.function("k_quantize_q8_1")?,
            f32_to_f16: m.function("k_f32_to_f16")?,
            gemv_q5_k_q8_1: m.function("k_gemv_q5_k_q8_1")?,
            gemv_q5_k_q8_1_mt_2rows: m.function("k_gemv_q5_k_q8_1_mt_2rows")?,
            gemv_q5_k_q8_1_m1_2rows_sk4: m.function("k_gemv_q5_k_q8_1_m1_2rows_sk4")?,
            grouped_gemv_q5_k_q8_1: m.function("k_grouped_gemv_q5_k_q8_1")?,
            grouped_gemv_q5_k_q8_1_mt_2rows: m.function("k_grouped_gemv_q5_k_q8_1_mt_2rows")?,
            gemv_q8_0_q8_1: m.function("k_gemv_q8_0_q8_1")?,
            gemv_q8_0_q8_1_splitk: m.function("k_gemv_q8_0_q8_1_splitk")?,
            dequant_q8_0_soa_f16: m.function("k_dequant_q8_0_soa_f16")?,
            gemv_q8_0_soa_q8_1_mt: m.function("k_gemv_q8_0_soa_q8_1_mt")?,
            gemv_q8_0_soa_q8_1_mt_2rows: m.function("k_gemv_q8_0_soa_q8_1_mt_2rows")?,
            grouped_gemv_q8_0_soa_q8_1_mt: m.function("k_grouped_gemv_q8_0_soa_q8_1_mt")?,
            grouped_gemv_q8_0_soa_q8_1_mt_2rows: m.function("k_grouped_gemv_q8_0_soa_q8_1_mt_2rows")?,
            gemv_q8_0_soa_q8_1_m1_sk2: m.function("k_gemv_q8_0_soa_q8_1_m1_sk2")?,
            gemv_q8_0_soa_q8_1_m1_2rows: m.function("k_gemv_q8_0_soa_q8_1_m1_2rows")?,
            gemv_bf16_f32: m.function("k_gemv_bf16_f32")?,
            gemv_bf16_f32_vec: m.function("k_gemv_bf16_f32_vec")?,
            swiglu_clamp: m.function("k_swiglu_clamp")?,
            add_inplace: m.function("k_add_inplace")?,
            moe_route_fast: m.function("k_moe_route_fast")?,
            kv_write_raw_f16: m.function("k_kv_write_raw_f16")?,
            dspark_attn_bidir_swa: m.function("k_dspark_attn_bidir_swa")?,
            dspark_logits_max_f32: m.function("k_dspark_logits_max_f32")?,
            dspark_logits_argmax_finalize: m.function("k_dspark_logits_argmax_finalize")?,
            dspark_logits_filter_cutoff: m.function("k_dspark_logits_filter_cutoff")?,
        })
    }
}

struct DsparkGraphs {
    pre_attn_l0: CudaGraphExec,
    post_attn_router: Vec<CudaGraphExec>,
    shexp_overlap: Vec<CudaGraphExec>,
    post_moe_to_next_attn: Vec<CudaGraphExec>,
    final_collapse: CudaGraphExec,
    head_q5k: CudaGraphExec,
    inject_main_hidden_ptr: u64,
    inject_kv: Vec<CudaGraphExec>,
}

#[inline]
unsafe fn pin_slice<T>(buf: &CudaPinnedBuffer, len: usize) -> &[T] {
    debug_assert!(len * core::mem::size_of::<T>() <= buf.bytes());
    core::slice::from_raw_parts(buf.as_ptr() as *const T, len)
}

#[inline]
unsafe fn pin_mut_slice<T>(buf: &mut CudaPinnedBuffer, len: usize) -> &mut [T] {
    debug_assert!(len * core::mem::size_of::<T>() <= buf.bytes());
    core::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut T, len)
}

pub struct Dspark1017Runner {
    graphs: Option<DsparkGraphs>,

    pub model: Dspark1017Model,
    pub pruned_vocab: Option<PrunedDraftVocab>,
    pub eff_vocab_size: usize,
    pub total_vram_bytes: usize,
    pub stats: DsparkRunnerStats,
    profile: DsparkProfileAccum,

    _draft_output_weight_owned: Option<CudaBuffer>,
    draft_output_weight_ptr: u64,
    draft_output_weight_ty: GgmlType,
    draft_output_weight_is_soa: bool,

    cublas: CublasHandle,
    stream: CudaStream,
    kernels: DsparkKernels,
    _module: CudaModule,
    pool: &'static Dsv41CpuPool,

    q2k_r4_cache: Option<DsparkQ2KR4Cache>,
    pending_r4_preload: Option<DsparkPreloadAsyncR4>,
    moe_scratch: DsparkCpuMoeScratch,

    cur_f32: CudaBuffer,
    dev_mask_emb_tail: CudaBuffer,
    h_collapsed: CudaBuffer,
    inp_buf: CudaBuffer,
    x_q8_1: CudaBuffer,
    grp_x_q8_1: CudaBuffer,
    grp_x_f16: CudaBuffer,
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
    dev_logit_block_max: CudaBuffer,
    dev_logit_block_idx: CudaBuffer,
    dev_logit_compact: CudaBuffer,
    kv_history_rings: [CudaBuffer; DSPARK_NUM_LAYERS],
    kv_history_valid_from: usize,
    ev_inject_done: CudaEvent,
    inject_pending: bool,

    pin_emb: CudaPinnedBuffer,
    pin_cur: CudaPinnedBuffer,
    pin_h_collapsed: CudaPinnedBuffer,
    pin_cpu_moe_out: CudaPinnedBuffer,
    pin_logits_row: CudaPinnedBuffer,
    pin_logit_compact: CudaPinnedBuffer,
    pin_topk_ids: CudaPinnedBuffer,
    pin_topk_wts: CudaPinnedBuffer,
    pin_pos: CudaPinnedBuffer,
    pin_inject_pos: CudaPinnedBuffer,
    pin_markov_e: CudaPinnedBuffer,
    markov_e_f32: Vec<f32>,
}

impl Drop for Dspark1017Runner {
    fn drop(&mut self) {
        if dspark_profile_enabled() && self.stats.draft_calls > 0 {
            let n = self.stats.draft_calls as f64;
            let p = &self.profile;
            eprintln!(
                "[dspark-profile] calls={} avg_total={:.2}ms | emb={:.0}us pre_attn={:.0}us attn={:.0}us post_attn+router={:.0}us shexp_launch={:.0}us cpu_moe={:.0}us h2d+post={:.0}us collapse={:.0}us head+mk0={:.0}us mk_rest={:.0}us | q2k_r4={} q8_soa={} woa_f16={} lazy_th={:.2} graphs={} uniq_exp={:.1} mk_steps={:.2} early_stops={} | k0=pmin:{}/s0roi:{}/postk:{} k_hist={:?}",
                self.stats.draft_calls,
                (self.stats.draft_us as f64) / (1000.0 * n),
                (p.emb_us as f64) / n,
                (p.pre_attn_us as f64) / n,
                (p.attn_us as f64) / n,
                (p.post_attn_router_us as f64) / n,
                (p.shexp_launch_us as f64) / n,
                (p.cpu_moe_us as f64) / n,
                (p.moe_h2d_post_us as f64) / n,
                (p.collapse_us as f64) / n,
                (p.head_markov0_us as f64) / n,
                (p.markov_rest_us as f64) / n,
                self.q2k_r4_cache.is_some(),
                dspark_use_q8_0_soa(),
                dspark_use_woa_f16(),
                dspark_lazy_head_thresh(),
                self.graphs.is_some(),
                (self.stats.draft_unique_experts as f64) / n,
                (self.stats.draft_markov_steps as f64) / n,
                self.stats.draft_early_stops,
                p.k0_pmin,
                p.k0_step0_roi,
                p.k0_post_k,
                p.k_hist,
            );
        }
    }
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
        return (argmax_f32_fast(logits) as i32, Vec::new());
    }
    let inv_t = 1.0f32 / temperature.max(1e-5);
    let k_keep = if top_k > 0 {
        top_k.min(top_n_qdist.max(1)).min(logits.len())
    } else {
        top_n_qdist.max(1).min(logits.len())
    };
    let pairs = select_top_k_logits(logits, k_keep, inv_t, top_k > 0);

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

#[allow(clippy::too_many_arguments)]
pub fn sample_compact_draft_candidates(
    ids: &[u32],
    vals: &[f32],
    eff_vocab_size: usize,
    pruned: Option<&PrunedDraftVocab>,
    temperature: f32,
    top_k: usize,
    top_n_qdist: usize,
    rng_u01: f64,
) -> Option<(i32, Vec<(i32, f32)>)> {
    if eff_vocab_size == 0 || ids.is_empty() || ids.len() != vals.len() {
        return None;
    }
    let map_id = |aidx: usize| -> i32 {
        match pruned {
            Some(pv) => pv.to_full_id(aidx),
            None => aidx as i32,
        }
    };
    let is_greedy = temperature <= 0.0 || top_k == 1;
    if is_greedy {
        let mut best_id = usize::MAX;
        let mut best_v = f32::NEG_INFINITY;
        for (&id, &v) in ids.iter().zip(vals.iter()) {
            let iu = id as usize;
            if iu >= eff_vocab_size {
                return None;
            }
            if v > best_v || (v == best_v && iu < best_id) {
                best_v = v;
                best_id = iu;
            }
        }
        if best_id == usize::MAX {
            return None;
        }
        return Some((map_id(best_id), Vec::new()));
    }

    let inv_t = 1.0f32 / temperature.max(1e-5);
    let k_keep = if top_k > 0 {
        top_k.min(top_n_qdist.max(1)).min(eff_vocab_size)
    } else {
        top_n_qdist.max(1).min(eff_vocab_size)
    };
    if top_k > 0 && ids.len() < k_keep {
        return None;
    }
    let mut pairs: Vec<(usize, f32)> = Vec::with_capacity(ids.len());
    for (&id, &v) in ids.iter().zip(vals.iter()) {
        let iu = id as usize;
        if iu >= eff_vocab_size {
            return None;
        }
        pairs.push((iu, v));
    }
    if k_keep < pairs.len() {
        pairs.select_nth_unstable_by(k_keep - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        pairs.truncate(k_keep);
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let max_l = pairs[0].1;
    if !max_l.is_finite() {
        return None;
    }
    let mut probs = Vec::with_capacity(pairs.len());
    let mut psum = 0.0f64;
    for &(id, lg) in &pairs {
        let p = (((lg - max_l) * inv_t) as f64).exp();
        probs.push((map_id(id), p));
        psum += p;
    }
    if psum <= 0.0 {
        let tid = probs[0].0;
        return Some((tid, vec![(tid, 1.0)]));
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
    Some((chosen, q_dist))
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
    pub fn load(
        rt: &mut Dsv41Runtime,
        gguf_path: &Path,
        prune_vocab: usize,
    ) -> Result<Self, String> {
        let pause_r4 = R4IdlePauseGuard::new();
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

        let (
            _draft_output_weight_owned,
            draft_output_weight_ptr,
            draft_output_weight_ty,
            draft_output_weight_is_soa,
            draft_output_vram_bytes,
        ) = if let Some(ref pv) = pruned_vocab {
            let out_info = rt
                .model
                .tensor_info("output.weight")
                .ok_or("target GGUF missing output.weight")?;
            let out_raw = rt
                .model
                .tensor_bytes("output.weight")
                .ok_or("target GGUF missing output.weight bytes")?;
            let out_ty = out_info.ggml_type;
            let out_row_bytes = out_ty.nbytes(rt.cfg.n_embd).map_err(|e| e.to_string())?;
            let use_q8_soa = dspark_use_q8_0_soa();
            let sub = pv.extract_pruned_rows(out_raw, out_row_bytes)?;
            let can_soa = use_q8_soa && out_ty == GgmlType::Q8_0 && sub.len() % 34 == 0;
            let buf = rt.ctx.alloc_bytes(sub.len())?;
            if can_soa {
                let mut soa = Vec::new();
                let n_threads = Dsv41RuntimeConfig::from_env_or_default().dspark_cpu_threads;
                let repack_pool = Dsv41CpuPool::global(n_threads);
                repack_q8_0_to_soa_into_par(&sub, &mut soa, repack_pool);
                buf.upload_at_async_raw(0, soa.as_ptr(), soa.len(), &stream)?;
                stream.synchronize()?;
            } else {
                buf.upload_at_async_raw(0, sub.as_ptr(), sub.len(), &stream)?;
                stream.synchronize()?;
            }
            let ptr = buf.as_device_ptr();
            let nbytes = buf.bytes();
            (Some(buf), ptr, out_ty, can_soa, nbytes)
        } else {
            (
                None,
                rt.output_weight_device_ptr(),
                rt.output_weight_ty(),
                rt.output_weight_is_q8_0_soa(),
                0usize,
            )
        };

        let pre_cfg = {
            let g = GgufModel::open(gguf_path).map_err(|e| e.to_string())?;
            Dspark1017Config::from_gguf(&g).map_err(|e| e.to_string())?
        };
        if pre_cfg.n_embd != rt.cfg.n_embd || pre_cfg.vocab_size != rt.vocab_size {
            return Err(format!(
                "DSpark config mismatch vs target: embd {}/{}, vocab {}/{}",
                pre_cfg.n_embd, rt.cfg.n_embd, pre_cfg.vocab_size, rt.vocab_size
            ));
        }

        let mut mask_emb_row = vec![0.0f32; pre_cfg.n_embd];
        dequant_token_row(
            &rt.model,
            pre_cfg.mask_token_id,
            pre_cfg.n_embd,
            &mut mask_emb_row,
        )?;

        let b = pre_cfg.block_size;
        let d = pre_cfg.n_embd;
        let hc = pre_cfg.hc_mult;
        let n_head = pre_cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let ng = pre_cfg.o_group_count;
        let out_g = pre_cfg.o_lora_rank;
        let in_g = n_head * hd / ng;
        let ff = pre_cfg.n_ff;
        let max_q8_cols = (DSV41_MAX_SPEC_M * DSPARK_MAIN_HIDDEN_DIM).max(b * n_head * hd);

        let cur_f32 = rt.ctx.alloc_bytes(DSV41_MAX_SPEC_M * d * 4)?;
        let dev_mask_emb_tail = rt.ctx.alloc_bytes(b.saturating_sub(1).max(1) * d * 4)?;
        let h_collapsed = rt.ctx.alloc_bytes(b * d * 4)?;
        let inp_buf = rt.ctx.alloc_bytes(b * hc * d * 4)?;
        let x_q8_1 = rt.ctx.alloc_bytes((max_q8_cols / 32) * BLOCK_Q8_1_BYTES)?;
        let grp_x_q8_1 = rt.ctx.alloc_bytes(b * (in_g / 32) * BLOCK_Q8_1_BYTES)?;
        let grp_x_f16 = rt.ctx.alloc_bytes(b * ng * in_g * 2)?;
        let grp_y = rt.ctx.alloc_bytes(b * out_g * 4)?;
        let hc_partials = rt.ctx.alloc_bytes(b * 25 * 8 * 4)?;
        let attn_pre = rt.ctx.alloc_bytes(b * hc * 4)?;
        let attn_post = rt.ctx.alloc_bytes(b * hc * 4)?;
        let attn_comb = rt.ctx.alloc_bytes(b * hc * hc * 4)?;
        let pre_prev = rt.ctx.alloc_bytes(b * hc * 4)?;
        let ffn_post = rt.ctx.alloc_bytes(b * hc * 4)?;
        let ffn_comb = rt.ctx.alloc_bytes(b * hc * hc * 4)?;
        let qr = rt.ctx.alloc_bytes(b * pre_cfg.n_lora_q * 4)?;
        let q = rt.ctx.alloc_bytes(b * n_head * hd * 4)?;
        let kv_blk = rt.ctx.alloc_bytes(DSV41_MAX_SPEC_M * hd * 4)?;
        let attn_out = rt.ctx.alloc_bytes(b * n_head * hd * 4)?;
        let oa = rt.ctx.alloc_bytes(b * ng * out_g * 4)?;
        let shexp_gate = rt.ctx.alloc_bytes(b * ff * 4)?;
        let shexp_up = rt.ctx.alloc_bytes(b * ff * 4)?;
        let shexp_down = rt.ctx.alloc_bytes(b * d * 4)?;
        let moe_logits = rt.ctx.alloc_bytes(b * pre_cfg.n_expert * 4)?;
        let dev_topk_ids = rt.ctx.alloc_bytes(b * pre_cfg.n_expert_used * 4)?;
        let dev_topk_weights = rt.ctx.alloc_bytes(b * pre_cfg.n_expert_used * 4)?;
        let dev_cpu_moe_out = rt.ctx.alloc_bytes(b * d * 4)?;
        let dev_pos = rt.ctx.alloc_bytes(DSPARK_CAPTURE_MAX_M * 4)?;
        let dev_markov_e = rt.ctx.alloc_bytes(pre_cfg.markov_rank * 4)?;
        let dev_markov_e_q8_1 = rt
            .ctx
            .alloc_bytes((pre_cfg.markov_rank / 32).max(1) * BLOCK_Q8_1_BYTES)?;
        let dev_base_logits = rt.ctx.alloc_bytes(b * eff_vocab_size * 4)?;
        let dev_markov_delta = rt.ctx.alloc_bytes(eff_vocab_size * 4)?;
        let dev_logit_block_max = rt.ctx.alloc_bytes(DSPARK_LOGIT_REDUCE_BLOCKS * 4)?;
        let dev_logit_block_idx = rt.ctx.alloc_bytes(DSPARK_LOGIT_REDUCE_BLOCKS * 4)?;
        let logit_compact_bytes = 16 + DSPARK_LOGIT_COMPACT_CAP * 8;
        let dev_logit_compact = rt.ctx.alloc_bytes(logit_compact_bytes)?;
        let ev_inject_done = rt.ctx.new_event()?;
        let hist_ring_bytes = DSPARK_HISTORY_RING_SLOTS * hd * 2;
        let kv_history_rings = [
            rt.ctx.alloc_bytes(hist_ring_bytes)?,
            rt.ctx.alloc_bytes(hist_ring_bytes)?,
            rt.ctx.alloc_bytes(hist_ring_bytes)?,
        ];
        for r in &kv_history_rings {
            r.memset_zero_async(0, r.bytes(), &stream)?;
        }

        let mut pin_emb = rt.ctx.alloc_pinned_bytes(b * d * 4)?;
        // SAFETY: pin_emb holds b * d f32s and dev_mask_emb_tail holds (b - 1).max(1) * d f32s.
        unsafe {
            let emb_sl = pin_mut_slice::<f32>(&mut pin_emb, b * d);
            for t in 1..b {
                emb_sl[t * d..(t + 1) * d].copy_from_slice(&mask_emb_row);
            }
            if b > 1 {
                dev_mask_emb_tail.upload_at_async(
                    0,
                    &pin_slice::<f32>(&pin_emb, b * d)[d..b * d],
                    &stream,
                )?;
            }
        }
        let pin_cur = rt.ctx.alloc_pinned_bytes(b * d * 4)?;
        let pin_h_collapsed = rt.ctx.alloc_pinned_bytes(b * d * 4)?;
        let pin_cpu_moe_out = rt.ctx.alloc_pinned_bytes(b * d * 4)?;
        let pin_logits_row = rt.ctx.alloc_pinned_bytes(eff_vocab_size * 4)?;
        let pin_logit_compact = rt.ctx.alloc_pinned_bytes(logit_compact_bytes)?;
        let pin_topk_ids = rt.ctx.alloc_pinned_bytes(b * pre_cfg.n_expert_used.max(4) * 4)?;
        let pin_topk_wts = rt.ctx.alloc_pinned_bytes(b * pre_cfg.n_expert_used.max(4) * 4)?;
        let pin_pos = rt.ctx.alloc_pinned_bytes(DSPARK_CAPTURE_MAX_M * 4)?;
        let pin_inject_pos = rt.ctx.alloc_pinned_bytes(DSPARK_CAPTURE_MAX_M * 4)?;
        let pin_markov_e = rt.ctx.alloc_pinned_bytes(pre_cfg.markov_rank * 4)?;

        if grp_x_f16.bytes() >= 512 && grp_y.bytes() >= 1024 {
            grp_x_f16.memset_zero_async(0, 512, &stream)?;
            let _ = cublas.gemm_strided_batched_f16_in(
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                16,
                1,
                16,
                1.0,
                grp_x_f16.as_device_ptr(),
                16,
                0,
                grp_x_f16.as_device_ptr(),
                16,
                0,
                0.0,
                grp_y.as_device_ptr(),
                CUDA_R_32F,
                16,
                0,
                1,
                &stream,
            );
        }
        stream.synchronize()?;

        let n_threads = Dsv41RuntimeConfig::from_env_or_default().dspark_cpu_threads;
        let pool = Dsv41CpuPool::global(n_threads);
        let moe_scratch = DsparkCpuMoeScratch::new(b, pre_cfg.n_expert_used, d, ff);
        let markov_e_f32 = vec![0.0f32; pre_cfg.markov_rank];

        let scratch_bytes = cur_f32.bytes()
            + dev_mask_emb_tail.bytes()
            + h_collapsed.bytes()
            + inp_buf.bytes()
            + x_q8_1.bytes()
            + grp_x_q8_1.bytes()
            + grp_x_f16.bytes()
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
            + dev_markov_delta.bytes()
            + dev_logit_block_max.bytes()
            + dev_logit_block_idx.bytes()
            + dev_logit_compact.bytes()
            + 3 * hist_ring_bytes;

        let preloaded = if dspark_use_q2_k_r4() {
            rt.take_preloaded_dspark_r4(gguf_path)
        } else {
            None
        };
        let (mut preloaded_async_r4, preloaded_non_moe, markov_w1_warm) = match preloaded {
            Some(b) => (Some(b.async_r4), Some(b.non_moe), b.markov_w1_warm),
            None => (None, None, false),
        };

        let model = Dspark1017Model::load_with_pruned_vocab_preloaded(
            &rt.ctx,
            &stream,
            gguf_path,
            pruned_vocab.as_ref(),
            preloaded_non_moe,
            markov_w1_warm,
        )?;
        let cfg = &model.cfg;
        if cfg.n_embd != rt.cfg.n_embd || cfg.vocab_size != rt.vocab_size {
            return Err(format!(
                "DSpark config mismatch vs target: embd {}/{}, vocab {}/{}",
                cfg.n_embd, rt.cfg.n_embd, cfg.vocab_size, rt.vocab_size
            ));
        }

        let total_vram_bytes = model.total_vram_bytes + draft_output_vram_bytes + scratch_bytes;

        let (q2k_r4_cache, pending_r4_preload) = if dspark_use_q2_k_r4() {
            if let Some(mut async_r4) = preloaded_async_r4.take() {
                if rt.deterministic || async_r4.is_ready() {
                    if let Some((c, preload_ms)) = async_r4.join_cache() {
                        eprintln!(
                            "[dspark] claimed preloaded {} Q2_K routed experts -> BlockQ2KR4 ({:.1} MiB Zone-A THP, overlapped build {} ms)",
                            model.layers.len() * cfg.n_expert,
                            (c.total_bytes as f64) / (1024.0 * 1024.0),
                            preload_ms
                        );
                        (Some(c), None)
                    } else {
                        let t_rp = Instant::now();
                        let cache = DsparkQ2KR4Cache::build_all(
                            &model.layers,
                            cfg.n_expert,
                            d,
                            ff,
                            pool,
                            true,
                            Some((&model.gguf, &model.manifest)),
                        );
                        if let Some(ref c) = cache {
                            eprintln!(
                                "[dspark] repacked {} Q2_K routed experts -> BlockQ2KR4 ({:.1} MiB Zone-A THP) in {:.0} ms",
                                model.layers.len() * cfg.n_expert,
                                (c.total_bytes as f64) / (1024.0 * 1024.0),
                                t_rp.elapsed().as_secs_f64() * 1000.0
                            );
                        }
                        (cache, None)
                    }
                } else {
                    eprintln!(
                        "[dspark] non-MoE loaded; streaming {} Q2_K routed experts -> BlockQ2KR4 in background",
                        model.layers.len() * cfg.n_expert
                    );
                    (None, Some(async_r4))
                }
            } else {
                let t_rp = Instant::now();
                let cache = DsparkQ2KR4Cache::build_all(
                    &model.layers,
                    cfg.n_expert,
                    d,
                    ff,
                    pool,
                    true,
                    Some((&model.gguf, &model.manifest)),
                );
                if let Some(ref c) = cache {
                    eprintln!(
                        "[dspark] repacked {} Q2_K routed experts -> BlockQ2KR4 ({:.1} MiB Zone-A THP) in {:.0} ms",
                        model.layers.len() * cfg.n_expert,
                        (c.total_bytes as f64) / (1024.0 * 1024.0),
                        t_rp.elapsed().as_secs_f64() * 1000.0
                    );
                }
                (cache, None)
            }
        } else {
            if dspark_prefault_mmap() {
                let t_pf = Instant::now();
                let ranges: Vec<(usize, usize)> = model
                    .layers
                    .iter()
                    .flat_map(|l| {
                        let r = &l.routed_cpu;
                        [
                            (r.gate_ptr as usize, r.gate_mat_bytes * cfg.n_expert),
                            (r.up_ptr as usize, r.up_mat_bytes * cfg.n_expert),
                            (r.down_ptr as usize, r.down_mat_bytes * cfg.n_expert),
                        ]
                    })
                    .collect();
                for &(p, len) in &ranges {
                    madvise_willneed(p as *const u8, len);
                }
                pool.parallel_for(ranges.len(), &ranges, |rs, idx| unsafe {
                    let (p, len) = rs[idx];
                    let sl = core::slice::from_raw_parts(p as *const u8, len);
                    let _ = prefault_slice_pages(sl);
                });
                eprintln!(
                    "[dspark] pre-faulted raw routed mmap ({} tensors) in {:.0} ms",
                    ranges.len(),
                    t_pf.elapsed().as_secs_f64() * 1000.0
                );
            }
            (None, None)
        };

        if rt.runtime_cfg.cpu_r4
            && !rt.runtime_cfg.r4_eager
            && !rt.runtime_cfg.r4_max_mib_explicit
        {
            if rt.moe.backing_is_dax() {
                let per_layer_vram = if rt.vcache.enabled {
                    rt.vcache.per_layer_resident_counts()
                } else {
                    Vec::new()
                };
                let non_vram_r4_bytes = rt.moe.non_vram_r4_footprint_bytes(&per_layer_vram);
                let model_non_vram_r4_mib = if non_vram_r4_bytes > 0 {
                    Some((non_vram_r4_bytes.saturating_add(1024 * 1024 - 1)) / (1024 * 1024))
                } else {
                    None
                };
                let zone_a_avail_mib =
                    crate::cpu_iq::repack_r4::linux_zone_a_mem_bytes()
                        .map(|(_, avail)| avail / (1024 * 1024));
                let current_r4_arena_mib = rt.moe.r4_arena_bytes() / (1024 * 1024);
                let plan = crate::cpu_iq::repack_r4::compute_post_dspark_r4_budget_plan(
                    &rt.runtime_cfg,
                    current_r4_arena_mib,
                    q2k_r4_cache.is_some(),
                    zone_a_avail_mib,
                    model_non_vram_r4_mib,
                );
                let target_bytes = plan.budget_mib.saturating_mul(1024 * 1024);
                if rt.moe.r4_budget_bytes() > target_bytes {
                    rt.moe.shrink_r4_budget_bytes(target_bytes);
                    eprintln!(
                        "[dspark] clamped FSDAX target CPU R4 arena in-place to {} MiB (preserving {} repacked experts)",
                        plan.budget_mib,
                        rt.moe.r4_repacked_experts(),
                    );
                }
            } else if rt.runtime_cfg.r4_max_mib == DEFAULT_R4_MAX_MIB
                && rt.moe.r4_budget_bytes() > DSPARK_HYBRID_TARGET_R4_MAX_MIB * 1024 * 1024
            {
                rt.moe.set_r4_limits_mode_ext(
                    DSPARK_HYBRID_TARGET_R4_MAX_MIB * 1024 * 1024,
                    rt.runtime_cfg.r4_min_hits.max(1),
                    rt.runtime_cfg.r4_max_repack_nt,
                    rt.runtime_cfg.r4_async,
                    rt.runtime_cfg.r4_iq1m_nolut,
                );
                rt.moe.set_r4_evict_policy(
                    rt.runtime_cfg.r4_evict_min_age_epochs,
                    rt.runtime_cfg.r4_evict_cooldown_epochs,
                );
                eprintln!(
                    "[dspark] capped target CPU R4 arena to {} MiB for hybrid host-RAM headroom",
                    DSPARK_HYBRID_TARGET_R4_MAX_MIB
                );
            }
        }

        let mut runner = Self {
            graphs: None,
            model,
            pruned_vocab,
            eff_vocab_size,
            total_vram_bytes,
            stats: DsparkRunnerStats::default(),
            profile: DsparkProfileAccum::default(),
            _draft_output_weight_owned,
            draft_output_weight_ptr,
            draft_output_weight_ty,
            draft_output_weight_is_soa,
            cublas,
            stream,
            kernels,
            _module: module,
            pool,
            q2k_r4_cache,
            pending_r4_preload,
            moe_scratch,
            cur_f32,
            dev_mask_emb_tail,
            h_collapsed,
            inp_buf,
            x_q8_1,
            grp_x_q8_1,
            grp_x_f16,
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
            dev_logit_block_max,
            dev_logit_block_idx,
            dev_logit_compact,
            kv_history_rings,
            kv_history_valid_from: 0,
            ev_inject_done,
            inject_pending: false,
            pin_emb,
            pin_cur,
            pin_h_collapsed,
            pin_cpu_moe_out,
            pin_logits_row,
            pin_logit_compact,
            pin_topk_ids,
            pin_topk_wts,
            pin_pos,
            pin_inject_pos,
            pin_markov_e,
            markov_e_f32,
        };

        if dspark_use_graphs() {
            match runner.capture_graphs(rt.dspark_main_hidden_device_ptr()) {
                Ok(g) => runner.graphs = Some(g),
                Err(e) => eprintln!("[dspark] CUDA Graph capture unavailable ({e}); using eager launches"),
            }
        }
        let ready_within_budget = runner.pending_r4_preload.as_ref().is_some_and(|pending| {
            const DSPARK_PRELOAD_SYNC_BUDGET_MS: u64 = 8_750;
            let deadline = pending.started_at
                + std::time::Duration::from_millis(DSPARK_PRELOAD_SYNC_BUDGET_MS);
            pending.wait_until(deadline)
        });
        if ready_within_budget {
            runner.wait_r4_ready();
        }
        drop(pause_r4);
        runner.pool.wake_idle_workers();
        Ok(runner)
    }

    #[inline]
    pub fn inject_done_event(&self) -> &CudaEvent {
        &self.ev_inject_done
    }

    pub fn poll_r4_ready(&mut self) -> bool {
        let Some(ref pending) = self.pending_r4_preload else {
            return true;
        };
        if !pending.is_ready() {
            return false;
        }
        self.wait_r4_ready();
        true
    }

    pub fn wait_r4_ready(&mut self) {
        if let Some(mut pending) = self.pending_r4_preload.take() {
            if let Some((c, preload_ms)) = pending.join_cache() {
                eprintln!(
                    "[dspark] claimed async preloaded {} Q2_K routed experts -> BlockQ2KR4 ({:.1} MiB Zone-A THP, overlapped build {} ms)",
                    self.model.layers.len() * self.model.cfg.n_expert,
                    (c.total_bytes as f64) / (1024.0 * 1024.0),
                    preload_ms
                );
                self.q2k_r4_cache = Some(c);
            }
            self.pool.wake_idle_workers();
        }
    }

    #[inline]
    pub fn take_inject_pending(&mut self) -> bool {
        let was = self.inject_pending;
        self.inject_pending = false;
        was
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.inject_pending = false;
        self.model.reset_kv(&self.stream)?;
        for r in &self.kv_history_rings {
            r.memset_zero_async(0, r.bytes(), &self.stream)?;
        }
        self.kv_history_valid_from = 0;
        self.stream.synchronize()
    }

    pub fn invalidate_kv(&mut self) {
        self.model.committed_seq_len = 0;
        self.kv_history_valid_from = usize::MAX;
    }

    pub fn can_rewind_kv(&self, new_seq_len: usize, slot_seq_len: usize) -> bool {
        if self.kv_history_valid_from == usize::MAX {
            return false;
        }
        if self.model.committed_seq_len != slot_seq_len || new_seq_len > slot_seq_len {
            return false;
        }
        if new_seq_len == slot_seq_len {
            return true;
        }
        let need_start = new_seq_len.saturating_sub(self.model.cfg.sliding_window);
        need_start >= self.kv_history_valid_from
    }

    pub fn rewind_kv(&mut self, new_seq_len: usize) -> Result<(), String> {
        if new_seq_len == self.model.committed_seq_len {
            return Ok(());
        }
        let swa = self.model.cfg.sliding_window;
        let need_start = new_seq_len.saturating_sub(swa);
        if new_seq_len > self.model.committed_seq_len || need_start < self.kv_history_valid_from {
            return Err(format!(
                "DSpark rewind_kv({new_seq_len}) out of history range [{}..={}]",
                self.kv_history_valid_from, self.model.committed_seq_len
            ));
        }
        if new_seq_len == 0 {
            return self.reset();
        }
        let row_bytes = DSV41_HEAD_DIM * 2;
        let mut pos = need_start;
        while pos < new_seq_len {
            let dst_slot = pos % swa;
            let src_slot = pos % DSPARK_HISTORY_RING_SLOTS;
            let seg = (new_seq_len - pos)
                .min(swa - dst_slot)
                .min(DSPARK_HISTORY_RING_SLOTS - src_slot);
            let nbytes = seg * row_bytes;
            for il in 0..self.model.cfg.block_count {
                let src_ptr =
                    self.kv_history_rings[il].as_device_ptr() + (src_slot * row_bytes) as u64;
                self.model.mtp_kv_rings[il].copy_from_dev_async(
                    dst_slot * row_bytes,
                    src_ptr,
                    nbytes,
                    &self.stream,
                )?;
            }
            pos += seg;
        }
        self.stream.synchronize()?;
        self.inject_pending = false;
        self.model.committed_seq_len = new_seq_len;
        Ok(())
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

    #[allow(clippy::too_many_arguments)]
    fn launch_hc_pre_rms_norm_q8_1(
        &self,
        x_dev: u64,
        pre_dev: u64,
        w_dev: u64,
        y_f32_dev: u64,
        y_q8_1_dev: u64,
        nt: usize,
        dim: usize,
        take0: bool,
    ) -> Result<(), String> {
        let mut x = x_dev;
        let mut pre = pre_dev;
        let mut w = w_dev;
        let mut yf = y_f32_dev;
        let mut yq = y_q8_1_dev;
        let mut nt_i = nt as i32;
        let mut d_i = dim as i32;
        let mut eps = self.model.cfg.rms_eps;
        let mut t0 = if take0 { 1i32 } else { 0i32 };
        unsafe {
            self.kernels.hc_pre_rms_norm_q8_1.launch(
                (nt as u32, 1, 1),
                (512, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut pre as *mut _ as *mut c_void,
                    &mut w as *mut _ as *mut c_void,
                    &mut yf as *mut _ as *mut c_void,
                    &mut yq as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut t0 as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_rms_norm_q8_1(
        &self,
        x_dev: u64,
        w_dev: u64,
        y_f32_dev: u64,
        y_q8_1_dev: u64,
        rows: usize,
        dim: usize,
    ) -> Result<(), String> {
        let mut x = x_dev;
        let mut w = w_dev;
        let mut yf = y_f32_dev;
        let mut yq = y_q8_1_dev;
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut eps = self.model.cfg.rms_eps;
        unsafe {
            self.kernels.rms_norm_q8_1.launch(
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut w as *mut _ as *mut c_void,
                    &mut yf as *mut _ as *mut c_void,
                    &mut yq as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn launch_rope_to_q8_1(
        &self,
        x_dev: u64,
        q8_out_dev: u64,
        nt: usize,
        n_heads: usize,
        sin_sign: f32,
    ) -> Result<(), String> {
        let hd = DSV41_HEAD_DIM;
        let n_rot = self.model.cfg.n_rot;
        let n_nope = hd - n_rot;
        let mut x = x_dev;
        let mut pos = self.dev_pos.as_device_ptr();
        let mut q8 = q8_out_dev;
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
        let total_blks = nt * n_heads * (hd >> 5);
        unsafe {
            self.kernels.rope_dsv41_to_q8_1.launch(
                (div_ceil(total_blks, 4), 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut pos as *mut _ as *mut c_void,
                    &mut q8 as *mut _ as *mut c_void,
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
    fn launch_hc_post_inplace_pre_rms_norm_q8_1(
        &self,
        cur_dev: u64,
        post_dev: u64,
        comb_dev: u64,
        pre_attn_dev: u64,
        norm_w_dev: u64,
        y_f32_dev: u64,
        y_q8_1_dev: u64,
        nt: usize,
        dim: usize,
    ) -> Result<(), String> {
        let mut cur = cur_dev;
        let mut res = self.inp_buf.as_device_ptr();
        let mut post = post_dev;
        let mut comb = comb_dev;
        let mut pre = pre_attn_dev;
        let mut nw = norm_w_dev;
        let mut yf = y_f32_dev;
        let mut yq = y_q8_1_dev;
        let mut nt_i = nt as i32;
        let mut d_i = dim as i32;
        let mut eps = self.model.cfg.rms_eps;
        unsafe {
            self.kernels.hc_post_inplace_pre_rms_norm_q8_1.launch(
                (nt as u32, 1, 1),
                (512, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut cur as *mut _ as *mut c_void,
                    &mut res as *mut _ as *mut c_void,
                    &mut post as *mut _ as *mut c_void,
                    &mut comb as *mut _ as *mut c_void,
                    &mut pre as *mut _ as *mut c_void,
                    &mut nw as *mut _ as *mut c_void,
                    &mut yf as *mut _ as *mut c_void,
                    &mut yq as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_dev(
        &self,
        w_ptr: u64,
        w_ty: GgmlType,
        is_q8_0_soa: bool,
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
                    if is_q8_0_soa {
                        if m == 1 {
                            if n <= 2048 {
                                self.kernels.gemv_q8_0_soa_q8_1_m1_sk2.launch(
                                    (div_ceil(n, 2), 1, 1),
                                    (128, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut wp as *mut _ as *mut c_void,
                                        &mut xq as *mut _ as *mut c_void,
                                        &mut yp as *mut _ as *mut c_void,
                                        &mut n_i as *mut _ as *mut c_void,
                                        &mut k_i as *mut _ as *mut c_void,
                                    ],
                                )
                            } else {
                                self.kernels.gemv_q8_0_soa_q8_1_m1_2rows.launch(
                                    (div_ceil(n, 8), 1, 1),
                                    (128, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut wp as *mut _ as *mut c_void,
                                        &mut xq as *mut _ as *mut c_void,
                                        &mut yp as *mut _ as *mut c_void,
                                        &mut n_i as *mut _ as *mut c_void,
                                        &mut k_i as *mut _ as *mut c_void,
                                    ],
                                )
                            }
                        } else if (2..=5).contains(&m) && n >= 2048 {
                            self.kernels.gemv_q8_0_soa_q8_1_mt_2rows.launch(
                                (div_ceil(n, 8), 1, 1),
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
                            self.kernels.gemv_q8_0_soa_q8_1_mt.launch(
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
                    } else if n <= 2048 {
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
                    if (2..=5).contains(&m) && n >= 2048 {
                        self.kernels.gemv_q5_k_q8_1_mt_2rows.launch(
                            (div_ceil(n, 8), 1, 1),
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
                    if m <= 8 && (k & 7) == 0 {
                        self.kernels.gemv_bf16_f32_vec.launch(
                            (div_ceil(n, 2), 1, 1),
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
                    } else {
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
            }
            other => Err(format!("DSpark matmul_dev unsupported dtype {other:?}")),
        }
    }

    fn apply_rope(&self, x_dev: u64, nt: usize, n_heads: usize, sin_sign: f32) -> Result<(), String> {
        self.apply_rope_at(x_dev, self.dev_pos.as_device_ptr(), nt, n_heads, sin_sign)
    }

    fn apply_rope_at(
        &self,
        x_dev: u64,
        pos_dev: u64,
        nt: usize,
        n_heads: usize,
        sin_sign: f32,
    ) -> Result<(), String> {
        let hd = DSV41_HEAD_DIM;
        let n_rot = self.model.cfg.n_rot;
        let n_nope = hd - n_rot;
        let mut x = x_dev;
        let mut pos = pos_dev;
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
        // SAFETY: device pointers and rope parameters match k_rope_dsv41 ABI.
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

    fn launch_pre_attn_layer(&self, il: usize, with_hc_init: bool) -> Result<(), String> {
        let b = self.model.cfg.block_size;
        let d = self.model.cfg.n_embd;
        let hc = self.model.cfg.hc_mult;
        let n_head = self.model.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let n_lora_q = self.model.cfg.n_lora_q;
        let lyr = &self.model.layers[il];

        if with_hc_init {
            if b > 1 {
                self.cur_f32.copy_from_dev_async(
                    d * 4,
                    self.dev_mask_emb_tail.as_device_ptr(),
                    (b - 1) * d * 4,
                    &self.stream,
                )?;
            }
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

        self.hc_mixes(
            lyr.hc_attn_fn,
            lyr.hc_attn_scale,
            lyr.hc_attn_base,
            self.attn_pre.as_device_ptr(),
            self.attn_post.as_device_ptr(),
            self.attn_comb.as_device_ptr(),
            b,
        )?;
        if hc == 4 && d == 5120 {
            self.launch_hc_pre_rms_norm_q8_1(
                self.inp_buf.as_device_ptr(),
                if il == 0 { 0 } else { self.pre_prev.as_device_ptr() },
                self.model.weight_bufs[lyr.attn_norm.buf_idx].as_device_ptr(),
                self.cur_f32.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                b,
                d,
                il == 0,
            )?;
        } else {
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
        }

        self.matmul_dev(
            self.model.weight_bufs[lyr.wq_a.buf_idx].as_device_ptr(),
            lyr.wq_a.ty,
            lyr.wq_a.is_q8_0_soa,
            self.cur_f32.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            self.qr.as_device_ptr(),
            b,
            n_lora_q,
            d,
            true,
        )?;
        self.matmul_dev(
            self.model.weight_bufs[lyr.wkv.buf_idx].as_device_ptr(),
            lyr.wkv.ty,
            lyr.wkv.is_q8_0_soa,
            self.cur_f32.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            self.kv_blk.as_device_ptr(),
            b,
            hd,
            d,
            true,
        )?;
        let wqb_ready = if n_lora_q <= 1280
            && (n_lora_q & 31) == 0
            && matches!(lyr.wq_b.ty, GgmlType::Q8_0 | GgmlType::Q5_K)
        {
            self.launch_rms_norm_q8_1(
                self.qr.as_device_ptr(),
                self.model.weight_bufs[lyr.attn_q_a_norm.buf_idx].as_device_ptr(),
                self.qr.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                b,
                n_lora_q,
            )?;
            true
        } else {
            self.rms_norm(
                self.qr.as_device_ptr(),
                self.model.weight_bufs[lyr.attn_q_a_norm.buf_idx].as_device_ptr(),
                self.qr.as_device_ptr(),
                b,
                n_lora_q,
            )?;
            false
        };
        self.matmul_dev(
            self.model.weight_bufs[lyr.wq_b.buf_idx].as_device_ptr(),
            lyr.wq_b.ty,
            lyr.wq_b.is_q8_0_soa,
            self.qr.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            self.q.as_device_ptr(),
            b,
            n_head * hd,
            n_lora_q,
            wqb_ready,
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
        Ok(())
    }

    fn launch_bidir_attn(&self, il: usize, anchor_pos: usize) -> Result<(), String> {
        let b = self.model.cfg.block_size;
        let n_head = self.model.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let lyr = &self.model.layers[il];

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
            )
        }
    }

    fn launch_post_attn_router(&self, il: usize) -> Result<(), String> {
        let b = self.model.cfg.block_size;
        let d = self.model.cfg.n_embd;
        let hc = self.model.cfg.hc_mult;
        let n_head = self.model.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let ng = self.model.cfg.o_group_count;
        let out_g = self.model.cfg.o_lora_rank;
        let in_g = n_head * hd / ng;
        let n_exp = self.model.cfg.n_expert;
        let top_k_exp = self.model.cfg.n_expert_used;
        let lyr = &self.model.layers[il];

        let woa_ptr = self.model.weight_bufs[lyr.wo_a.buf_idx].as_device_ptr();
        if lyr.wo_a.ty == GgmlType::F16 {
            self.apply_rope(self.attn_out.as_device_ptr(), b, n_head, -1.0)?;
            let total_elems = b * ng * in_g;
            let mut src_f = self.attn_out.as_device_ptr();
            let mut dst_h = self.grp_x_f16.as_device_ptr();
            let mut n_i = total_elems as i32;
            unsafe {
                self.kernels.f32_to_f16.launch(
                    (div_ceil((total_elems + 3) / 4, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut src_f as *mut _ as *mut c_void,
                        &mut dst_h as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            self.cublas.gemm_strided_batched_f16_in(
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                out_g,
                b,
                in_g,
                1.0,
                woa_ptr,
                in_g,
                (out_g * in_g) as i64,
                self.grp_x_f16.as_device_ptr(),
                ng * in_g,
                in_g as i64,
                0.0,
                self.oa.as_device_ptr(),
                CUDA_R_32F,
                ng * out_g,
                out_g as i64,
                ng,
                &self.stream,
            )?;
        } else {
            if (hd & 31) == 0 && ((hd - self.model.cfg.n_rot) & 31) == 0 {
                self.launch_rope_to_q8_1(
                    self.attn_out.as_device_ptr(),
                    self.x_q8_1.as_device_ptr(),
                    b,
                    n_head,
                    -1.0,
                )?;
            } else {
                self.apply_rope(self.attn_out.as_device_ptr(), b, n_head, -1.0)?;
                self.quantize_q8_1(
                    self.attn_out.as_device_ptr(),
                    self.x_q8_1.as_device_ptr(),
                    b,
                    ng * in_g,
                )?;
            }

            match lyr.wo_a.ty {
                GgmlType::Q5_K => {
                    let mut wp = woa_ptr;
                    let mut xq = self.x_q8_1.as_device_ptr();
                    let mut yp = self.oa.as_device_ptr();
                    let mut m_i = b as i32;
                    let mut ng_i = ng as i32;
                    let mut og_i = out_g as i32;
                    let mut ig_i = in_g as i32;
                    if (2..=5).contains(&b) && (out_g & 1) == 0 {
                        // SAFETY: wo_a is grouped Q5_K with even out_g, x_q8_1 holds b*ng*nb32 Q8_1 blocks, and oa holds b*ng*out_g f32s.
                        unsafe {
                            self.kernels.grouped_gemv_q5_k_q8_1_mt_2rows.launch(
                                (div_ceil(ng * out_g, 8), 1, 1),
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
                    } else {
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
                }
                GgmlType::Q8_0 => {
                    if lyr.wo_a.is_q8_0_soa && b <= 8 {
                        let mut wp = woa_ptr;
                        let mut xq = self.x_q8_1.as_device_ptr();
                        let mut yp = self.oa.as_device_ptr();
                        let mut m_i = b as i32;
                        let mut ng_i = ng as i32;
                        let mut og_i = out_g as i32;
                        let mut ig_i = in_g as i32;
                        if (2..=5).contains(&b) && (out_g & 1) == 0 {
                            // SAFETY: wo_a is grouped Q8_0 SoA with even out_g and 16-byte-aligned group stride, x_q8_1 holds b*ng*nb Q8_1 blocks, and oa holds b*ng*out_g f32s.
                            unsafe {
                                self.kernels.grouped_gemv_q8_0_soa_q8_1_mt_2rows.launch(
                                    (div_ceil(ng * out_g, 8), 1, 1),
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
                        } else {
                            // SAFETY: wo_a is grouped Q8_0 SoA with 16-byte-aligned group stride, x_q8_1 holds b*ng*nb Q8_1 blocks, and oa holds b*ng*out_g f32s.
                            unsafe {
                                self.kernels.grouped_gemv_q8_0_soa_q8_1_mt.launch(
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
                    } else {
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
                                lyr.wo_a.is_q8_0_soa,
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
                }
                other => {
                    return Err(format!("DSpark wo_a unsupported dtype {other:?}"));
                }
            }
        }

        self.matmul_dev(
            self.model.weight_bufs[lyr.wo_b.buf_idx].as_device_ptr(),
            lyr.wo_b.ty,
            lyr.wo_b.is_q8_0_soa,
            self.oa.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            self.cur_f32.as_device_ptr(),
            b,
            d,
            ng * out_g,
            false,
        )?;

        if hc == 4 && d == 5120 {
            self.launch_hc_post_inplace_pre_rms_norm_q8_1(
                self.cur_f32.as_device_ptr(),
                self.attn_post.as_device_ptr(),
                self.attn_comb.as_device_ptr(),
                self.attn_pre.as_device_ptr(),
                self.model.weight_bufs[lyr.ffn_norm.buf_idx].as_device_ptr(),
                self.cur_f32.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                b,
                d,
            )?;
        } else {
            self.hc_post_inplace(
                self.cur_f32.as_device_ptr(),
                self.attn_post.as_device_ptr(),
                self.attn_comb.as_device_ptr(),
                b,
            )?;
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
            self.rms_norm(
                self.cur_f32.as_device_ptr(),
                self.model.weight_bufs[lyr.ffn_norm.buf_idx].as_device_ptr(),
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
        }

        self.matmul_dev(
            self.model.weight_bufs[lyr.ffn_gate_inp.buf_idx].as_device_ptr(),
            lyr.ffn_gate_inp.ty,
            lyr.ffn_gate_inp.is_q8_0_soa,
            self.cur_f32.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            self.moe_logits.as_device_ptr(),
            b,
            n_exp,
            d,
            true,
        )?;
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
            )
        }
    }

    fn launch_shexp_overlap(&self, il: usize) -> Result<(), String> {
        let b = self.model.cfg.block_size;
        let d = self.model.cfg.n_embd;
        let ff = self.model.cfg.n_ff;
        let lyr = &self.model.layers[il];

        self.hc_mixes(
            lyr.hc_ffn_fn,
            lyr.hc_ffn_scale,
            lyr.hc_ffn_base,
            self.pre_prev.as_device_ptr(),
            self.ffn_post.as_device_ptr(),
            self.ffn_comb.as_device_ptr(),
            b,
        )?;
        self.matmul_dev(
            self.model.weight_bufs[lyr.ffn_gate_shexp.buf_idx].as_device_ptr(),
            lyr.ffn_gate_shexp.ty,
            lyr.ffn_gate_shexp.is_q8_0_soa,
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
            lyr.ffn_up_shexp.is_q8_0_soa,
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
            lyr.ffn_down_shexp.is_q8_0_soa,
            self.shexp_gate.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            self.shexp_down.as_device_ptr(),
            b,
            d,
            ff,
            false,
        )
    }

    fn launch_post_moe(&self) -> Result<(), String> {
        let b = self.model.cfg.block_size;
        let d = self.model.cfg.n_embd;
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
        self.hc_post_inplace(
            self.shexp_down.as_device_ptr(),
            self.ffn_post.as_device_ptr(),
            self.ffn_comb.as_device_ptr(),
            b,
        )
    }

    fn launch_final_collapse(&self) -> Result<(), String> {
        let b = self.model.cfg.block_size;
        let d = self.model.cfg.n_embd;
        let hc = self.model.cfg.hc_mult;
        self.launch_post_moe()?;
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
        self.rms_norm(
            self.h_collapsed.as_device_ptr(),
            self.model.weight_bufs[self.model.output_norm.buf_idx].as_device_ptr(),
            self.cur_f32.as_device_ptr(),
            b,
            d,
        )?;
        if matches!(self.draft_output_weight_ty, GgmlType::Q5_K | GgmlType::Q8_0) {
            self.quantize_q8_1(
                self.cur_f32.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                b,
                d,
            )?;
        }
        Ok(())
    }

    fn launch_head_q5k(&self) -> Result<(), String> {
        let b = self.model.cfg.block_size;
        let d = self.model.cfg.n_embd;
        self.matmul_dev(
            self.draft_output_weight_ptr,
            self.draft_output_weight_ty,
            self.draft_output_weight_is_soa,
            self.cur_f32.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            self.dev_base_logits.as_device_ptr(),
            b,
            self.eff_vocab_size,
            d,
            matches!(self.draft_output_weight_ty, GgmlType::Q5_K | GgmlType::Q8_0),
        )
    }

    fn launch_head_q5k_row(&self, tok_idx: usize) -> Result<(), String> {
        let d = self.model.cfg.n_embd;
        let q8_row_bytes = (d >> 5) * BLOCK_Q8_1_BYTES;
        let mut wp = self.draft_output_weight_ptr;
        let mut xq = self.x_q8_1.as_device_ptr() + (tok_idx * q8_row_bytes) as u64;
        let mut yp = self.dev_base_logits.as_device_ptr()
            + (tok_idx * self.eff_vocab_size * 4) as u64;
        let mut n_i = self.eff_vocab_size as i32;
        let mut k_i = d as i32;
        unsafe {
            self.kernels.gemv_q5_k_q8_1_m1_2rows_sk4.launch(
                (div_ceil(self.eff_vocab_size, 2), 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut wp as *mut _ as *mut c_void,
                    &mut xq as *mut _ as *mut c_void,
                    &mut yp as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn capture_one<F: FnOnce(&Self) -> Result<(), String>>(
        &self,
        f: F,
    ) -> Result<CudaGraphExec, String> {
        self.stream.begin_capture()?;
        let res = f(self);
        match res {
            Ok(()) => self.stream.end_capture_instantiate(),
            Err(e) => {
                let _ = self.stream.end_capture_instantiate();
                Err(e)
            }
        }
    }

    fn launch_inject_kv_chunk(
        &self,
        chunk_hidden_ptr: u64,
        chunk_pos_ptr: u64,
        chunk: usize,
    ) -> Result<(), String> {
        let d = self.model.cfg.n_embd;
        let hd = DSV41_HEAD_DIM;
        let swa = self.model.cfg.sliding_window;
        let fc_ptr = self.model.weight_bufs[self.model.fc.buf_idx].as_device_ptr();

        self.matmul_dev(
            fc_ptr,
            self.model.fc.ty,
            self.model.fc.is_q8_0_soa,
            chunk_hidden_ptr,
            self.x_q8_1.as_device_ptr(),
            self.cur_f32.as_device_ptr(),
            chunk,
            d,
            DSPARK_MAIN_HIDDEN_DIM,
            false,
        )?;
        self.rms_norm(
            self.cur_f32.as_device_ptr(),
            self.model.weight_bufs[self.model.enc_output_norm.buf_idx].as_device_ptr(),
            self.cur_f32.as_device_ptr(),
            chunk,
            d,
        )?;
        self.quantize_q8_1(
            self.cur_f32.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            chunk,
            d,
        )?;

        for il in 0..self.model.cfg.block_count {
            let lyr = &self.model.layers[il];
            let wkv_ptr = self.model.weight_bufs[lyr.wkv.buf_idx].as_device_ptr();
            self.matmul_dev(
                wkv_ptr,
                lyr.wkv.ty,
                lyr.wkv.is_q8_0_soa,
                self.cur_f32.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                self.kv_blk.as_device_ptr(),
                chunk,
                hd,
                d,
                true,
            )?;
            self.rms_norm(
                self.kv_blk.as_device_ptr(),
                self.model.weight_bufs[lyr.attn_kv_a_norm.buf_idx].as_device_ptr(),
                self.kv_blk.as_device_ptr(),
                chunk,
                hd,
            )?;
            self.apply_rope_at(self.kv_blk.as_device_ptr(), chunk_pos_ptr, chunk, 1, 1.0)?;

            let mut kvp = self.kv_blk.as_device_ptr();
            let mut ringp = self.model.mtp_kv_rings[il].as_device_ptr();
            let mut posp = chunk_pos_ptr;
            let mut nt_i = chunk as i32;
            let mut hd_i = hd as i32;
            let mut rs_i = swa as i32;
            // SAFETY: device pointers and ring size match k_kv_write_raw_f16 ABI.
            unsafe {
                self.kernels.kv_write_raw_f16.launch(
                    (div_ceil(chunk * hd, 256), 1, 1),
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

            let mut hringp = self.kv_history_rings[il].as_device_ptr();
            let mut hrs_i = DSPARK_HISTORY_RING_SLOTS as i32;
            // SAFETY: kv_history_rings holds DSPARK_HISTORY_RING_SLOTS rows of hd f16 elements.
            unsafe {
                self.kernels.kv_write_raw_f16.launch(
                    (div_ceil(chunk * hd, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut kvp as *mut _ as *mut c_void,
                        &mut hringp as *mut _ as *mut c_void,
                        &mut posp as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                        &mut hrs_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        Ok(())
    }

    fn capture_graphs(&self, main_hidden_ptr: Option<u64>) -> Result<DsparkGraphs, String> {
        self.stream.synchronize()?;
        let n_layers = self.model.cfg.block_count;
        let pre_attn_l0 = self.capture_one(|s| s.launch_pre_attn_layer(0, true))?;
        let mut post_attn_router = Vec::with_capacity(n_layers);
        let mut shexp_overlap = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            post_attn_router.push(self.capture_one(|s| s.launch_post_attn_router(il))?);
            shexp_overlap.push(self.capture_one(|s| s.launch_shexp_overlap(il))?);
        }
        let mut post_moe_to_next_attn = Vec::with_capacity(n_layers.saturating_sub(1));
        for il in 0..n_layers.saturating_sub(1) {
            post_moe_to_next_attn.push(self.capture_one(|s| {
                s.launch_post_moe()?;
                s.launch_pre_attn_layer(il + 1, false)
            })?);
        }
        let final_collapse = self.capture_one(|s| s.launch_final_collapse())?;
        let head_q5k = self.capture_one(|s| s.launch_head_q5k())?;
        let mut inject_kv = Vec::new();
        let inject_main_hidden_ptr = main_hidden_ptr.unwrap_or(0);
        if inject_main_hidden_ptr != 0 {
            let pos_ptr = self.dev_pos.as_device_ptr();
            inject_kv.reserve(DSV41_MAX_SPEC_M);
            for chunk in 1..=DSV41_MAX_SPEC_M {
                inject_kv.push(
                    self.capture_one(|s| {
                        s.launch_inject_kv_chunk(inject_main_hidden_ptr, pos_ptr, chunk)
                    })?,
                );
            }
        }
        self.stream.synchronize()?;
        Ok(DsparkGraphs {
            pre_attn_l0,
            post_attn_router,
            shexp_overlap,
            post_moe_to_next_attn,
            final_collapse,
            head_q5k,
            inject_main_hidden_ptr,
            inject_kv,
        })
    }

    pub fn inject_committed_kv(
        &mut self,
        rt: &Dsv41Runtime,
        start_pos: usize,
        n_committed: usize,
    ) -> Result<(), String> {
        self.inject_committed_kv_async(rt, start_pos, n_committed)?;
        if self.inject_pending {
            self.stream.synchronize()?;
            self.inject_pending = false;
        }
        Ok(())
    }

    pub fn inject_committed_kv_async(
        &mut self,
        rt: &Dsv41Runtime,
        start_pos: usize,
        n_committed: usize,
    ) -> Result<(), String> {
        if n_committed == 0 {
            return Ok(());
        }
        let main_hidden_ptr = rt
            .dspark_main_hidden_device_ptr()
            .ok_or("rt.dspark_main_hidden capture is not enabled")?;
        let t0 = Instant::now();
        if self.inject_pending {
            self.ev_inject_done.synchronize()?;
            self.inject_pending = false;
        }
        let d = self.model.cfg.n_embd;
        let hd = DSV41_HEAD_DIM;
        let swa = self.model.cfg.sliding_window;
        let cap_n = n_committed.min(DSPARK_CAPTURE_MAX_M);
        let cap_start_pos = start_pos + (n_committed - cap_n);
        let end_pos = start_pos + n_committed;

        // SAFETY: pin_inject_pos and dev_pos hold DSPARK_CAPTURE_MAX_M i32 elements and cap_n <= DSPARK_CAPTURE_MAX_M.
        unsafe {
            let pos_sl = pin_mut_slice::<i32>(&mut self.pin_inject_pos, cap_n);
            for j in 0..cap_n {
                pos_sl[j] = (cap_start_pos + j) as i32;
            }
            self.dev_pos
                .upload_at_async(0, pin_slice::<i32>(&self.pin_inject_pos, cap_n), &self.stream)?;
        }

        let fc_ptr = self.model.weight_bufs[self.model.fc.buf_idx].as_device_ptr();
        let (wf_ptr, wf_bytes, xf_ptr, xf_bytes, cur_all_ptr, cur_all_bytes, kv_all_ptr, kv_all_bytes) =
            rt.dspark_inject_scratch();
        let can_gemm_batch = cap_n > DSV41_MAX_SPEC_M
            && self.model.fc.ty == GgmlType::Q8_0
            && self.model.fc.is_q8_0_soa
            && self
                .model
                .layers
                .iter()
                .all(|l| l.wkv.ty == GgmlType::Q8_0 && l.wkv.is_q8_0_soa)
            && wf_bytes >= 64 * DSPARK_MAIN_HIDDEN_DIM * 2
            && wf_bytes >= hd * d * 2
            && xf_bytes >= cap_n * DSPARK_MAIN_HIDDEN_DIM * 2
            && cur_all_bytes >= cap_n * d * 4
            && kv_all_bytes >= cap_n * hd * 4;

        if can_gemm_batch {
            {
                let n_elems = cap_n * DSPARK_MAIN_HIDDEN_DIM;
                let mut src_p = main_hidden_ptr;
                let mut dst_p = xf_ptr;
                let mut n_i = n_elems as i32;
                // SAFETY: main_hidden_ptr holds cap_n * DSPARK_MAIN_HIDDEN_DIM f32s and xf_ptr holds equal f16s.
                unsafe {
                    self.kernels.f32_to_f16.launch(
                        (div_ceil((n_elems + 3) / 4, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut src_p as *mut _ as *mut c_void,
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            let tile_n = ((wf_bytes / (DSPARK_MAIN_HIDDEN_DIM * 2)) & !63)
                .max(64)
                .min(d);
            let mut row_off = 0usize;
            while row_off < d {
                let n_sub = (d - row_off).min(tile_n);
                let mut wp = fc_ptr;
                let mut dst_wf = wf_ptr;
                let mut ro_i = row_off as i32;
                let mut ntot_i = d as i32;
                let mut nsub_i = n_sub as i32;
                let mut k_i = DSPARK_MAIN_HIDDEN_DIM as i32;
                // SAFETY: fc_ptr is Q8_0 SoA (d x DSPARK_MAIN_HIDDEN_DIM) and wf_ptr holds n_sub * K f16s.
                unsafe {
                    self.kernels.dequant_q8_0_soa_f16.launch(
                        (div_ceil(n_sub * (DSPARK_MAIN_HIDDEN_DIM >> 5), 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut dst_wf as *mut _ as *mut c_void,
                            &mut ro_i as *mut _ as *mut c_void,
                            &mut ntot_i as *mut _ as *mut c_void,
                            &mut nsub_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
                self.cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n_sub,
                    cap_n,
                    DSPARK_MAIN_HIDDEN_DIM,
                    1.0,
                    wf_ptr,
                    DSPARK_MAIN_HIDDEN_DIM,
                    0,
                    xf_ptr,
                    DSPARK_MAIN_HIDDEN_DIM,
                    0,
                    0.0,
                    cur_all_ptr + (row_off * 4) as u64,
                    CUDA_R_32F,
                    d,
                    0,
                    1,
                    &self.stream,
                )?;
                row_off += n_sub;
            }

            self.rms_norm(
                cur_all_ptr,
                self.model.weight_bufs[self.model.enc_output_norm.buf_idx].as_device_ptr(),
                cur_all_ptr,
                cap_n,
                d,
            )?;
            {
                let n_elems = cap_n * d;
                let mut src_p = cur_all_ptr;
                let mut dst_p = xf_ptr;
                let mut n_i = n_elems as i32;
                // SAFETY: cur_all_ptr holds cap_n * d f32s and xf_ptr holds >= cap_n * d f16s.
                unsafe {
                    self.kernels.f32_to_f16.launch(
                        (div_ceil((n_elems + 3) / 4, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut src_p as *mut _ as *mut c_void,
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }

            let pos_all_ptr = self.dev_pos.as_device_ptr();
            for il in 0..self.model.cfg.block_count {
                let lyr = &self.model.layers[il];
                let mut wkv_p = self.model.weight_bufs[lyr.wkv.buf_idx].as_device_ptr();
                let mut dst_wf = wf_ptr;
                let mut ro_i = 0i32;
                let mut ntot_i = hd as i32;
                let mut nsub_i = hd as i32;
                let mut k_i = d as i32;
                // SAFETY: wkv is Q8_0 SoA (hd x d) and wf_ptr holds >= hd * d f16s.
                unsafe {
                    self.kernels.dequant_q8_0_soa_f16.launch(
                        (div_ceil(hd * (d >> 5), 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wkv_p as *mut _ as *mut c_void,
                            &mut dst_wf as *mut _ as *mut c_void,
                            &mut ro_i as *mut _ as *mut c_void,
                            &mut ntot_i as *mut _ as *mut c_void,
                            &mut nsub_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
                self.cublas
                    .gemm_f16_tn_f32(wf_ptr, xf_ptr, kv_all_ptr, cap_n, hd, d, &self.stream)?;
                self.rms_norm(
                    kv_all_ptr,
                    self.model.weight_bufs[lyr.attn_kv_a_norm.buf_idx].as_device_ptr(),
                    kv_all_ptr,
                    cap_n,
                    hd,
                )?;
                self.apply_rope_at(kv_all_ptr, pos_all_ptr, cap_n, 1, 1.0)?;

                let mut kvp = kv_all_ptr;
                let mut ringp = self.model.mtp_kv_rings[il].as_device_ptr();
                let mut posp = pos_all_ptr;
                let mut nt_i = cap_n as i32;
                let mut hd_i = hd as i32;
                let mut rs_i = swa as i32;
                // SAFETY: kv_all_ptr holds cap_n * hd f32s and mtp_kv_rings holds swa * hd f16s.
                unsafe {
                    self.kernels.kv_write_raw_f16.launch(
                        (div_ceil(cap_n * hd, 256), 1, 1),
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

                let mut hringp = self.kv_history_rings[il].as_device_ptr();
                let mut hrs_i = DSPARK_HISTORY_RING_SLOTS as i32;
                // SAFETY: kv_history_rings holds DSPARK_HISTORY_RING_SLOTS * hd f16s.
                unsafe {
                    self.kernels.kv_write_raw_f16.launch(
                        (div_ceil(cap_n * hd, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut kvp as *mut _ as *mut c_void,
                            &mut hringp as *mut _ as *mut c_void,
                            &mut posp as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void,
                            &mut hrs_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            self.stream.synchronize()?;
        } else if cap_n <= DSV41_MAX_SPEC_M
            && self
                .graphs
                .as_ref()
                .is_some_and(|g| g.inject_main_hidden_ptr == main_hidden_ptr && cap_n <= g.inject_kv.len())
        {
            if let Some(ref g) = self.graphs {
                g.inject_kv[cap_n - 1].launch(&self.stream)?;
            }
            self.ev_inject_done.record(&self.stream)?;
            self.inject_pending = true;
        } else {
            let mut off = 0usize;
            while off < cap_n {
                let chunk = (cap_n - off).min(DSV41_MAX_SPEC_M);
                let chunk_hidden_ptr =
                    main_hidden_ptr + (off * DSPARK_MAIN_HIDDEN_DIM * 4) as u64;
                let chunk_pos_ptr = self.dev_pos.as_device_ptr() + (off * 4) as u64;
                self.launch_inject_kv_chunk(chunk_hidden_ptr, chunk_pos_ptr, chunk)?;
                off += chunk;
            }
            self.ev_inject_done.record(&self.stream)?;
            self.inject_pending = true;
        }
        if cap_start_pos != self.model.committed_seq_len
            || self.kv_history_valid_from > cap_start_pos
        {
            self.kv_history_valid_from = cap_start_pos;
        }
        self.kv_history_valid_from = self
            .kv_history_valid_from
            .max(end_pos.saturating_sub(DSPARK_HISTORY_RING_SLOTS));
        self.model.committed_seq_len = end_pos;
        self.stats.inject_calls += 1;
        self.stats.inject_tokens += cap_n as u64;
        self.stats.inject_us += t0.elapsed().as_micros() as u64;
        Ok(())
    }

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
        let mut last_logits = Vec::new();
        let mut off = 0usize;
        while off < prompt.len() {
            let take = (prompt.len() - off).min(rt.max_chunk);
            let is_last = off + take == prompt.len();
            let lg = rt.forward_chunk(&prompt[off..off + take], &prompt[..off + take], off, is_last)?;
            self.inject_committed_kv(rt, off, take)?;
            if is_last {
                last_logits = lg.unwrap_or_default();
            }
            off += take;
        }
        Ok(last_logits)
    }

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
        self.draft_block_5_with_live_costs(
            rt,
            anchor_tok,
            anchor_pos,
            temperature,
            top_k,
            rng_state,
            scheduler,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_5_with_live_costs(
        &mut self,
        rt: &Dsv41Runtime,
        anchor_tok: i32,
        anchor_pos: usize,
        temperature: f32,
        top_k: usize,
        rng_state: &mut u64,
        scheduler: &DsparkConfidenceScheduler,
        live_costs: Option<&LiveVerifyCostTracker>,
    ) -> Result<DsparkBlockOutput, String> {
        if self.model.committed_seq_len != anchor_pos {
            return Err(format!(
                "DSpark KV ring out of sync: committed_seq_len={} != anchor_pos={anchor_pos}",
                self.model.committed_seq_len
            ));
        }
        if self.pending_r4_preload.is_some() {
            self.wait_r4_ready();
        }
        let _pause_r4 = R4IdlePauseGuard::new();
        let t_all = Instant::now();
        let prof = dspark_profile_enabled();
        let b = self.model.cfg.block_size;
        let d = self.model.cfg.n_embd;
        let ff = self.model.cfg.n_ff;
        let top_k_exp = self.model.cfg.n_expert_used;
        let n_sel = b * top_k_exp;
        let n_layers = self.model.cfg.block_count;

        let (_draft_ids, draft_pos) =
            build_dspark_block_inputs(anchor_tok, anchor_pos, self.model.cfg.mask_token_id);

        let t_stage = Instant::now();
        unsafe {
            let emb0 = pin_mut_slice::<f32>(&mut self.pin_emb, d);
            dequant_token_row(&rt.model, anchor_tok, d, emb0)?;
            let pos_sl = pin_mut_slice::<i32>(&mut self.pin_pos, b);
            pos_sl.copy_from_slice(&draft_pos[..b]);
            self.cur_f32
                .upload_at_async(0, pin_slice::<f32>(&self.pin_emb, d), &self.stream)?;
            self.dev_pos
                .upload_at_async(0, pin_slice::<i32>(&self.pin_pos, b), &self.stream)?;
        }
        if prof {
            self.profile.emb_us += t_stage.elapsed().as_micros() as u64;
        }

        for il in 0..n_layers {
            if il == 0 {
                let ts = Instant::now();
                if let Some(ref g) = self.graphs {
                    g.pre_attn_l0.launch(&self.stream)?;
                } else {
                    self.launch_pre_attn_layer(0, true)?;
                }
                if prof {
                    self.stream.synchronize()?;
                    self.profile.pre_attn_us += ts.elapsed().as_micros() as u64;
                }
            }

            let ts_attn = Instant::now();
            self.launch_bidir_attn(il, anchor_pos)?;
            if prof {
                self.stream.synchronize()?;
                self.profile.attn_us += ts_attn.elapsed().as_micros() as u64;
            }

            let ts_post = Instant::now();
            if let Some(ref g) = self.graphs {
                g.post_attn_router[il].launch(&self.stream)?;
            } else {
                self.launch_post_attn_router(il)?;
            }
            unsafe {
                self.cur_f32.download_at_async(
                    0,
                    pin_mut_slice::<f32>(&mut self.pin_cur, b * d),
                    &self.stream,
                )?;
                self.dev_topk_ids.download_at_async(
                    0,
                    pin_mut_slice::<u32>(&mut self.pin_topk_ids, n_sel),
                    &self.stream,
                )?;
                self.dev_topk_weights.download_at_async(
                    0,
                    pin_mut_slice::<f32>(&mut self.pin_topk_wts, n_sel),
                    &self.stream,
                )?;
            }
            self.stream.synchronize()?;
            self.inject_pending = false;
            if prof {
                self.profile.post_attn_router_us += ts_post.elapsed().as_micros() as u64;
            }

            let ts_sh = Instant::now();
            if let Some(ref g) = self.graphs {
                g.shexp_overlap[il].launch(&self.stream)?;
            } else {
                self.launch_shexp_overlap(il)?;
            }
            if il + 1 == n_layers {
                let rank = self.model.cfg.markov_rank;
                let mw2_t = self.model.markov_w2;
                let mw2_ptr = self.model.weight_bufs[mw2_t.buf_idx].as_device_ptr();
                self.model
                    .lookup_markov_embed_f32(anchor_tok, &mut self.markov_e_f32)?;
                match mw2_t.ty {
                    GgmlType::F16 => {
                        unsafe {
                            let e16 = pin_mut_slice::<u16>(&mut self.pin_markov_e, rank);
                            for r in 0..rank {
                                e16[r] = f32_to_f16(self.markov_e_f32[r]);
                            }
                            self.dev_markov_e.upload_at_async(
                                0,
                                pin_slice::<u16>(&self.pin_markov_e, rank),
                                &self.stream,
                            )?;
                        }
                        self.cublas.gemm_strided_batched_f16_in(
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            self.eff_vocab_size,
                            1,
                            rank,
                            1.0,
                            mw2_ptr,
                            rank,
                            0,
                            self.dev_markov_e.as_device_ptr(),
                            rank,
                            0,
                            0.0,
                            self.dev_markov_delta.as_device_ptr(),
                            CUDA_R_32F,
                            self.eff_vocab_size,
                            0,
                            1,
                            &self.stream,
                        )?;
                    }
                    other => {
                        unsafe {
                            let ef = pin_mut_slice::<f32>(&mut self.pin_markov_e, rank);
                            ef.copy_from_slice(&self.markov_e_f32);
                            self.dev_markov_e.upload_at_async(
                                0,
                                pin_slice::<f32>(&self.pin_markov_e, rank),
                                &self.stream,
                            )?;
                        }
                        self.matmul_dev(
                            mw2_ptr,
                            other,
                            mw2_t.is_q8_0_soa,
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
            }
            if prof {
                self.profile.shexp_launch_us += ts_sh.elapsed().as_micros() as u64;
            }

            let t_cpu = Instant::now();
            let clamp_exp = self
                .model
                .cfg
                .swiglu_clamp_exp
                .get(il)
                .copied()
                .unwrap_or(10.0);
            if let Some(ref r4_cache) = self.q2k_r4_cache {
                let host_cur = unsafe { pin_slice::<f32>(&self.pin_cur, b * d) };
                let host_ids = unsafe { pin_slice::<u32>(&self.pin_topk_ids, n_sel) };
                let host_wts = unsafe { pin_slice::<f32>(&self.pin_topk_wts, n_sel) };
                let out_acc = unsafe { pin_mut_slice::<f32>(&mut self.pin_cpu_moe_out, b * d) };
                let uniq = eval_dspark_layer_q2_k_r4_moe(
                    self.pool,
                    il,
                    b,
                    d,
                    ff,
                    top_k_exp,
                    clamp_exp,
                    host_cur,
                    host_ids,
                    host_wts,
                    r4_cache,
                    &mut self.moe_scratch,
                    out_acc,
                );
                self.stats.draft_unique_experts += uniq as u64;
            } else {
                let host_cur = unsafe { pin_slice::<f32>(&self.pin_cur, b * d) };
                let host_ids = unsafe { pin_slice::<u32>(&self.pin_topk_ids, n_sel) };
                let host_wts = unsafe { pin_slice::<f32>(&self.pin_topk_wts, n_sel) };
                let out_acc = unsafe { pin_mut_slice::<f32>(&mut self.pin_cpu_moe_out, b * d) };
                let nb_in = d / QK_K;
                let mut q8_toks = vec![vec![BlockQ8K::default(); nb_in]; b];
                for t in 0..b {
                    quantize_row_q8_k(&host_cur[t * d..(t + 1) * d], &mut q8_toks[t]);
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
                out_acc.fill(0.0);
                let routed = &self.model.layers[il].routed_cpu;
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
                        out_acc,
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
                            let dst = &mut out_acc[t * d..(t + 1) * d];
                            let src = &exp_out[mi * d..(mi + 1) * d];
                            for i in 0..d {
                                dst[i] += w * src[i];
                            }
                        }
                    }
                }
            }
            let cpu_dt = t_cpu.elapsed().as_micros() as u64;
            self.stats.draft_cpu_moe_us += cpu_dt;
            if prof {
                self.profile.cpu_moe_us += cpu_dt;
            }

            let ts_h2d = Instant::now();
            unsafe {
                self.dev_cpu_moe_out.upload_at_async(
                    0,
                    pin_slice::<f32>(&self.pin_cpu_moe_out, b * d),
                    &self.stream,
                )?;
            }
            if il + 1 < n_layers {
                if let Some(ref g) = self.graphs {
                    g.post_moe_to_next_attn[il].launch(&self.stream)?;
                } else {
                    self.launch_post_moe()?;
                    self.launch_pre_attn_layer(il + 1, false)?;
                }
                if prof {
                    self.stream.synchronize()?;
                    self.profile.moe_h2d_post_us += ts_h2d.elapsed().as_micros() as u64;
                }
            }
        }

        let ts_col = Instant::now();
        if let Some(ref g) = self.graphs {
            g.final_collapse.launch(&self.stream)?;
        } else {
            self.launch_final_collapse()?;
        }
        unsafe {
            self.h_collapsed.download_at_async(
                0,
                pin_mut_slice::<f32>(&mut self.pin_h_collapsed, b * d),
                &self.stream,
            )?;
        }
        self.stream.synchronize()?;
        if prof {
            self.profile.collapse_us += ts_col.elapsed().as_micros() as u64;
        }

        let rank = self.model.cfg.markov_rank;
        let mw2_t = self.model.markov_w2;
        let mw2_ptr = self.model.weight_bufs[mw2_t.buf_idx].as_device_ptr();
        let can_lazy_q5k = self.draft_output_weight_ty == GgmlType::Q5_K && (d % 1024) == 0;
        let lazy_thresh = dspark_lazy_head_thresh();
        let mut raw_confs = Vec::with_capacity(b);
        let mut tokens = Vec::with_capacity(b);
        let mut prev = anchor_tok;
        let mut surv = 1.0f32;
        let mut head_launched = false;
        let mut use_lazy_head = false;

        for i in 0..b {
            let ts_mk = Instant::now();
            if i > 0 {
                self.model
                    .lookup_markov_embed_f32(prev, &mut self.markov_e_f32)?;
            }
            let conf_i = {
                let h_all = unsafe { pin_slice::<f32>(&self.pin_h_collapsed, b * d) };
                eval_confidence_head(
                    &self.model.conf_proj_host,
                    &h_all[i * d..(i + 1) * d],
                    &self.markov_e_f32,
                )
            };
            raw_confs.push(conf_i);
            if !scheduler.should_continue_markov_step(i, conf_i, surv) {
                self.stats.draft_early_stops += 1;
                if prof && i == 0 {
                    self.profile.k0_pmin += 1;
                }
                break;
            }
            if i == 0 {
                if let Some(lc) = live_costs {
                    if !scheduler.can_reach_live_roi_from_step0(conf_i, b, lc) {
                        self.stats.draft_early_stops += 1;
                        if prof {
                            self.profile.k0_step0_roi += 1;
                        }
                        break;
                    }
                }
            }
            surv *= (conf_i * scheduler.conf_calib).clamp(0.0, 1.0);
            self.stats.draft_markov_steps += 1;

            if !head_launched {
                if can_lazy_q5k && conf_i < lazy_thresh {
                    use_lazy_head = true;
                } else if let Some(ref g) = self.graphs {
                    g.head_q5k.launch(&self.stream)?;
                } else {
                    self.launch_head_q5k()?;
                }
                head_launched = true;
            }
            if use_lazy_head {
                self.launch_head_q5k_row(i)?;
            }

            let row_byte_off = i * self.eff_vocab_size * 4;
            let row_ptr = self.dev_base_logits.as_device_ptr() + row_byte_off as u64;
            let delta_ptr: u64 = if i == 0 {
                self.dev_markov_delta.as_device_ptr()
            } else {
                match mw2_t.ty {
                    GgmlType::F16 => {
                        unsafe {
                            let e16 = pin_mut_slice::<u16>(&mut self.pin_markov_e, rank);
                            for r in 0..rank {
                                e16[r] = f32_to_f16(self.markov_e_f32[r]);
                            }
                            self.dev_markov_e.upload_at_async(
                                0,
                                pin_slice::<u16>(&self.pin_markov_e, rank),
                                &self.stream,
                            )?;
                        }
                        self.cublas.gemm_strided_batched_f16_in(
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            self.eff_vocab_size,
                            1,
                            rank,
                            1.0,
                            mw2_ptr,
                            rank,
                            0,
                            self.dev_markov_e.as_device_ptr(),
                            rank,
                            0,
                            1.0,
                            row_ptr,
                            CUDA_R_32F,
                            self.eff_vocab_size,
                            0,
                            1,
                            &self.stream,
                        )?;
                        0u64
                    }
                    other => {
                        unsafe {
                            let ef = pin_mut_slice::<f32>(&mut self.pin_markov_e, rank);
                            ef.copy_from_slice(&self.markov_e_f32);
                            self.dev_markov_e.upload_at_async(
                                0,
                                pin_slice::<f32>(&self.pin_markov_e, rank),
                                &self.stream,
                            )?;
                        }
                        self.matmul_dev(
                            mw2_ptr,
                            other,
                            mw2_t.is_q8_0_soa,
                            self.dev_markov_e.as_device_ptr(),
                            self.dev_markov_e_q8_1.as_device_ptr(),
                            self.dev_markov_delta.as_device_ptr(),
                            1,
                            self.eff_vocab_size,
                            rank,
                            false,
                        )?;
                        self.dev_markov_delta.as_device_ptr()
                    }
                }
            };

            let u01 = next_rng_u01(rng_state);
            let is_greedy = temperature <= 0.0 || top_k == 1;
            let compact_base = self.dev_logit_compact.as_device_ptr();
            let mut lp = row_ptr;
            let mut dp = delta_ptr;
            let mut bmax_p = self.dev_logit_block_max.as_device_ptr();
            let mut bidx_p = self.dev_logit_block_idx.as_device_ptr();
            let mut cnt_p = compact_base + 8;
            let mut n_i = self.eff_vocab_size as i32;
            // SAFETY: device pointers and counts match k_dspark_logits_max_f32 ABI.
            unsafe {
                self.kernels.dspark_logits_max_f32.launch(
                    (DSPARK_LOGIT_REDUCE_BLOCKS as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut lp as *mut _ as *mut c_void,
                        &mut dp as *mut _ as *mut c_void,
                        &mut bmax_p as *mut _ as *mut c_void,
                        &mut bidx_p as *mut _ as *mut c_void,
                        &mut cnt_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut out_max_p = compact_base;
            let mut out_argmax_p = compact_base + 4;
            let mut nb_i = DSPARK_LOGIT_REDUCE_BLOCKS as i32;
            // SAFETY: device pointers match k_dspark_logits_argmax_finalize ABI.
            unsafe {
                self.kernels.dspark_logits_argmax_finalize.launch(
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut bmax_p as *mut _ as *mut c_void,
                        &mut bidx_p as *mut _ as *mut c_void,
                        &mut out_max_p as *mut _ as *mut c_void,
                        &mut out_argmax_p as *mut _ as *mut c_void,
                        &mut nb_i as *mut _ as *mut c_void,
                    ],
                )?;
            }

            let (tok_i, q_dist) = if is_greedy {
                // SAFETY: pin_logit_compact holds at least 4 u32 header words.
                unsafe {
                    self.dev_logit_compact.download_at_async(
                        0,
                        pin_mut_slice::<u32>(&mut self.pin_logit_compact, 4),
                        &self.stream,
                    )?;
                }
                self.stream.synchronize()?;
                let hdr = unsafe { pin_slice::<u32>(&self.pin_logit_compact, 4) };
                let aidx = (hdr[1] as usize).min(self.eff_vocab_size.saturating_sub(1));
                let full_id = match self.pruned_vocab {
                    Some(ref pv) => pv.to_full_id(aidx),
                    None => aidx as i32,
                };
                (full_id, Vec::new())
            } else {
                let inv_t = 1.0f32 / temperature.max(1e-5);
                let mut margin = 20.0f32 / inv_t;
                let mut ids_p = compact_base + 16;
                let mut vals_p = compact_base + 16 + (DSPARK_LOGIT_COMPACT_CAP * 4) as u64;
                let mut max_out_i = DSPARK_LOGIT_COMPACT_CAP as i32;
                // SAFETY: device pointers and capacities match k_dspark_logits_filter_cutoff ABI.
                unsafe {
                    self.kernels.dspark_logits_filter_cutoff.launch(
                        (DSPARK_LOGIT_REDUCE_BLOCKS as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut lp as *mut _ as *mut c_void,
                            &mut out_max_p as *mut _ as *mut c_void,
                            &mut ids_p as *mut _ as *mut c_void,
                            &mut vals_p as *mut _ as *mut c_void,
                            &mut cnt_p as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut margin as *mut _ as *mut c_void,
                            &mut max_out_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
                let total_words = 4 + 2 * DSPARK_LOGIT_COMPACT_CAP;
                // SAFETY: pin_logit_compact holds 16 + DSPARK_LOGIT_COMPACT_CAP * 8 bytes.
                unsafe {
                    self.dev_logit_compact.download_at_async(
                        0,
                        pin_mut_slice::<u32>(&mut self.pin_logit_compact, total_words),
                        &self.stream,
                    )?;
                }
                self.stream.synchronize()?;
                let compact_res = {
                    let words = unsafe { pin_slice::<u32>(&self.pin_logit_compact, total_words) };
                    let max_l = f32::from_bits(words[0]);
                    let cnt = words[2] as usize;
                    if max_l.is_finite() && cnt > 0 && cnt <= DSPARK_LOGIT_COMPACT_CAP {
                        let ids_sl = &words[4..4 + cnt];
                        let f32_all =
                            unsafe { pin_slice::<f32>(&self.pin_logit_compact, total_words) };
                        let vals_sl = &f32_all[4 + DSPARK_LOGIT_COMPACT_CAP..4 + DSPARK_LOGIT_COMPACT_CAP + cnt];
                        sample_compact_draft_candidates(
                            ids_sl,
                            vals_sl,
                            self.eff_vocab_size,
                            self.pruned_vocab.as_ref(),
                            temperature,
                            top_k,
                            64,
                            u01,
                        )
                    } else {
                        None
                    }
                };
                if let Some(res) = compact_res {
                    res
                } else {
                    unsafe {
                        self.dev_base_logits.download_at_async(
                            row_byte_off,
                            pin_mut_slice::<f32>(&mut self.pin_logits_row, self.eff_vocab_size),
                            &self.stream,
                        )?;
                    }
                    self.stream.synchronize()?;
                    let logits_row =
                        unsafe { pin_slice::<f32>(&self.pin_logits_row, self.eff_vocab_size) };
                    sample_draft_logits_slice(
                        logits_row,
                        self.pruned_vocab.as_ref(),
                        temperature,
                        top_k,
                        64,
                        u01,
                    )
                }
            };
            tokens.push(DsparkDraftToken {
                token_id: tok_i,
                raw_conf: conf_i,
                q_dist,
            });
            prev = tok_i;
            if prof {
                let d_us = ts_mk.elapsed().as_micros() as u64;
                if i == 0 {
                    self.profile.head_markov0_us += d_us;
                } else {
                    self.profile.markov_rest_us += d_us;
                }
            }
        }

        let used_confs = &raw_confs[..tokens.len()];
        let (k_post, _) = if let Some(lc) = live_costs {
            scheduler.select_live_post_draft_k(used_confs, lc)
        } else {
            scheduler.select_post_draft_k(used_confs)
        };
        if prof {
            if k_post == 0 && !tokens.is_empty() {
                self.profile.k0_post_k += 1;
            }
            self.profile.k_hist[k_post.min(5)] += 1;
        }
        tokens.truncate(k_post);

        let dt_us = t_all.elapsed().as_micros() as u64;
        self.stats.draft_calls += 1;
        self.stats.draft_us += dt_us;
        Ok(DsparkBlockOutput {
            tokens,
            raw_confs,
            low_roi_step: k_post == 0,
            draft_elapsed_ms: (dt_us as f32) / 1000.0,
        })
    }
}
