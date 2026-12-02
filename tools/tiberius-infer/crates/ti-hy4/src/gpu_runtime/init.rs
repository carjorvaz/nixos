use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;

use ti_cpu::{SkCode, HY4_D, HY4_E, HY4_TOPK};
use ti_cuda::{CublasHandle, CudaBuffer, CudaContext, CudaHostRegistration, CudaStream};
use ti_engram::{ENGRAM_COLS, ENGRAM_ROW_BYTES};
use ti_format::{Hy4Config, WeightFormat};
use ti_kv::{KvDtype, PagedKvPool, KV_BLOCK_SIZE};

use crate::attn::AttnPrecision;
use crate::dfly2::{
    dfly_tensor_candidates, resolve_dfly_tensor, DevTensorDesc, DflyDevState, DflyLayerDevHandles,
    DraftMode, DFLY_BMAX, DFLY_HIDDEN, DFLY_KMAX, DFLY_MLP_INTER, DFLY_NUM_LAYERS, DFLY_Q_LORA,
    DFLY_TOPN_CANDS,
};
use crate::engram_layer::EngramRuntime;
use crate::fast_moe::FastMoePool;
use crate::profile::{load_expert_profile, StepProfile, HY4_MOE_LAYERS};
use crate::vcache::{
    align4k, AdaptiveVcache, GpuExpertEntry, VcacheSlotState, VPROM_MAX_PER_LAYER, VPROM_RING,
    VPROM_RING_PINNED,
};
use crate::weights::{weight_fmt_to_sk, Hy4Weights};

use super::ptx::Kernels;
use super::telemetry::Hy4PhaseTelemetry;
use super::{
    EngramDevHandles, EngramGpuConsts, GpuMoeTask, GpuRuntimeOptions, HcTriple, HeadDevHandles,
    Hy4GpuRuntime, LayerDevHandles, PrefillAttnLayout, TrunkDevTensor, VpromSlot, ATTN_SUBCHUNK,
    HC_PRE_SPLITS, MAX_GPU_MOE_TASKS, MAX_LOGIT_ROWS, MAX_PREFILL_CHUNK, VRAM_HARD_CAP_BYTES,
};

fn validate_options(opts: &GpuRuntimeOptions) -> Result<(), String> {
    if opts.threads == 0 || opts.threads > 256 {
        return Err(format!(
            "invalid threads={} (expected 1..=256)",
            opts.threads
        ));
    }
    if opts.prefill_chunk == 0 {
        return Err("invalid prefill_chunk=0 (expected >= 1)".to_string());
    }
    if !opts.vcache_frac.is_finite() || !(0.0..=0.95).contains(&opts.vcache_frac) {
        return Err(format!(
            "invalid vcache_frac={} (expected finite in 0.0..=0.95)",
            opts.vcache_frac
        ));
    }
    if !opts.vcache_decay.is_finite() || opts.vcache_decay <= 0.0 || opts.vcache_decay > 1.0 {
        return Err(format!(
            "invalid vcache_decay={} (expected finite in (0.0, 1.0])",
            opts.vcache_decay
        ));
    }
    if opts.max_kv_tokens == 0 || opts.max_swa_slots == 0 {
        return Err(format!(
            "invalid KV config max_kv_tokens={} max_swa_slots={}",
            opts.max_kv_tokens, opts.max_swa_slots
        ));
    }
    Ok(())
}

fn parse_deterministic_env() -> Result<bool, String> {
    match std::env::var("TI_HY4_DETERMINISTIC") {
        Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "false" | "off" => Ok(false),
            "1" | "true" | "on" => Ok(true),
            other => Err(format!(
                "invalid TI_HY4_DETERMINISTIC='{other}' (expected 0|1|true|false|on|off)"
            )),
        },
        Err(_) => Ok(false),
    }
}

fn required_gpu_trunk_tensors(
    weights: &Hy4Weights,
    cfg: &Hy4Config,
    has_engram: bool,
    host_staged_embed: bool,
) -> BTreeSet<String> {
    let mut req = BTreeSet::new();
    if has_engram {
        for &layer_id in &weights.manifest.engram.layers {
            let p_eng = format!("model.layers.{layer_id}.engram_layer");
            for j in 0..4 {
                req.insert(format!("{p_eng}.key_projs.{j}.weight"));
            }
            req.insert(format!("{p_eng}.value_proj.weight"));
        }
    }
    for il in 0..cfg.n_layers {
        let l_p = format!("model.layers.{il}");
        let pa = format!("{l_p}.self_attn");
        let pm = format!("{l_p}.mlp");
        for p in [
            format!("{l_p}.hc_attn_layer.hc_pre"),
            format!("{l_p}.hc_mlp_layer.hc_pre"),
        ] {
            req.insert(format!("{p}.hc_fn"));
            req.insert(format!("{p}.hc_scale"));
            req.insert(format!("{p}.hc_base"));
        }
        req.insert(format!("{l_p}.input_layernorm.weight"));
        req.insert(format!("{pa}.q_a_proj.weight"));
        req.insert(format!("{pa}.q_a_layernorm.weight"));
        req.insert(format!("{pa}.q_b_proj.weight"));
        req.insert(format!("{pa}.linear_gate.weight"));
        req.insert(format!("{pa}.kv_a_proj_with_mqa.weight"));
        req.insert(format!("{pa}.kv_a_layernorm.weight"));
        req.insert(format!("{pa}.kv_b_proj.weight"));
        req.insert(format!("{pa}.learnable_sink_param"));
        req.insert(format!("{pa}.o_proj.weight"));
        req.insert(format!("{pa}.post_proj_norm.weight"));
        req.insert(format!("{l_p}.post_attention_layernorm.weight"));
        if il == 0 {
            req.insert(format!("{pm}.gate_proj.weight"));
            req.insert(format!("{pm}.up_proj.weight"));
            req.insert(format!("{pm}.down_proj.weight"));
            req.insert(format!("{pm}.post_fc2_norm.weight"));
        } else {
            req.insert(format!("{pm}.gate.weight"));
            req.insert(format!("{pm}.gate.e_score_correction_bias"));
            req.insert(format!("{pm}.routed_expert_down_proj.weight"));
            req.insert(format!("{pm}.shared_experts.gate_proj.weight"));
            req.insert(format!("{pm}.shared_experts.up_proj.weight"));
            req.insert(format!("{pm}.shared_experts.down_proj.weight"));
            req.insert(format!("{pm}.routed_expert_up_proj.weight"));
            req.insert(format!("{pm}.combine_output_norm.weight"));
        }
    }
    if !host_staged_embed {
        req.insert("model.embed_tokens.weight".to_string());
    }
    req.insert("model.hc_head.hc_head_fn".to_string());
    req.insert("model.hc_head.hc_head_scale".to_string());
    req.insert("model.hc_head.hc_head_base".to_string());
    req.insert("model.norm.weight".to_string());
    req.insert("lm_head.weight".to_string());
    req
}

fn upload_trunk_tensors(
    weights: &Hy4Weights,
    required: &BTreeSet<String>,
    ctx: &CudaContext,
    stream: &CudaStream,
) -> Result<(CudaBuffer, BTreeMap<String, TrunkDevTensor>, usize), String> {
    let mut names: Vec<String> = weights
        .manifest
        .trunk_tensors
        .keys()
        .filter(|n| required.contains(n.as_str()))
        .cloned()
        .collect();
    names.sort();

    let mut trunk_map: BTreeMap<String, TrunkDevTensor> = BTreeMap::new();
    let mut trunk_offsets: BTreeMap<String, (usize, usize, WeightFormat, usize, usize)> =
        BTreeMap::new();
    let mut trunk_cursor = 0usize;
    let mut max_w_f16_elems = 16_384usize * 3072usize;
    let mut actual_max_elems = 0usize;

    for name in &names {
        let tt = &weights.manifest.trunk_tensors[name];
        let aligned_off = (trunk_cursor + 255) & !255;
        let bytes = tt.bytes as usize;
        let (n, k) = match tt.shape.len() {
            2 => (tt.shape[0] as usize, tt.shape[1] as usize),
            1 => (tt.shape[0] as usize, 1),
            _ => (bytes, 1),
        };
        if tt.shape.len() == 2
            && name != "lm_head.weight"
            && name != "model.embed_tokens.weight"
        {
            actual_max_elems = actual_max_elems.max(n * k);
        }
        trunk_offsets.insert(name.clone(), (aligned_off, bytes, tt.format, n, k));
        trunk_cursor = aligned_off + bytes;
    }
    if actual_max_elems > 0 {
        max_w_f16_elems = actual_max_elems;
    }

    let d_trunk = ctx.alloc_bytes(trunk_cursor)?;
    let trunk_base = d_trunk.as_device_ptr();
    for name in &names {
        let (_, src) = weights.trunk_tensor(name)?;
        let (off, bytes, format, n, k) = trunk_offsets[name];
        d_trunk.upload_at_async(off, src, stream)?;
        trunk_map.insert(
            name.clone(),
            TrunkDevTensor {
                dev_ptr: trunk_base + off as u64,
                bytes,
                format,
                n,
                k,
            },
        );
    }
    stream.synchronize()?;
    Ok((d_trunk, trunk_map, max_w_f16_elems))
}

fn build_engram_handles(
    weights: &Hy4Weights,
    cfg: &Hy4Config,
    has_engram: bool,
    trunk_map: &BTreeMap<String, TrunkDevTensor>,
    ctx: &CudaContext,
    stream: &CudaStream,
) -> Result<(Vec<Option<usize>>, Vec<Option<EngramDevHandles>>, Vec<u64>), String> {
    let req_t = |k: &str| -> Result<TrunkDevTensor, String> {
        trunk_map
            .get(k)
            .copied()
            .ok_or_else(|| format!("missing GPU trunk tensor '{k}'"))
    };
    let mut engram_layer_map = vec![None; cfg.n_layers];
    let mut engram_layer_bytes = vec![0u64; cfg.n_layers];
    let mut engram_handles: Vec<Option<EngramDevHandles>> = Vec::with_capacity(cfg.n_layers);
    for _ in 0..cfg.n_layers {
        engram_handles.push(None);
    }
    if has_engram {
        for (mo, &layer_id) in weights.manifest.engram.layers.iter().enumerate() {
            let il = layer_id as usize;
            engram_layer_map[il] = Some(mo);
            let p_eng = format!("model.layers.{il}.engram_layer");
            let mut lnw = Vec::with_capacity(ENGRAM_COLS * 96);
            for c in 0..ENGRAM_COLS {
                lnw.extend(
                    weights.read_f32_vec(&format!("{p_eng}.lookup_per_head_norms.{c}.weight"))?,
                );
            }
            let mut kv_bias = Vec::with_capacity(5 * cfg.hidden);
            for j in 0..4 {
                kv_bias.extend(weights.read_f32_vec(&format!("{p_eng}.key_projs.{j}.bias"))?);
            }
            kv_bias.extend(weights.read_f32_vec(&format!("{p_eng}.value_proj.bias"))?);

            let mut egate = Vec::with_capacity(4 * cfg.hidden);
            let mut hcs = Vec::with_capacity(4 * cfg.hidden);
            for j in 0..4 {
                let nk = weights.read_f32_vec(&format!("{p_eng}.norm_key.{j}.weight"))?;
                let nq = weights.read_f32_vec(&format!("{p_eng}.norm_query.{j}.weight"))?;
                for (&a, &b) in nk.iter().zip(nq.iter()) {
                    egate.push(a * b);
                }
                hcs.extend(
                    weights.read_f32_vec(&format!("{p_eng}.unified_per_hc_scales.{j}"))?,
                );
            }
            let pre_gamma = weights.read_f32_vec(&format!("{p_eng}.unified_pre_gamma"))?;

            let d_lnw = ctx.alloc_bytes(lnw.len() * 4)?;
            let d_kvb = ctx.alloc_bytes(kv_bias.len() * 4)?;
            let d_egate = ctx.alloc_bytes(egate.len() * 4)?;
            let d_pre_gamma = ctx.alloc_bytes(pre_gamma.len() * 4)?;
            let d_hcs = ctx.alloc_bytes(hcs.len() * 4)?;
            d_lnw.upload_async(&lnw, stream)?;
            d_kvb.upload_async(&kv_bias, stream)?;
            d_egate.upload_async(&egate, stream)?;
            d_pre_gamma.upload_async(&pre_gamma, stream)?;
            d_hcs.upload_async(&hcs, stream)?;
            stream.synchronize()?;

            let key_projs = [
                req_t(&format!("{p_eng}.key_projs.0.weight"))?,
                req_t(&format!("{p_eng}.key_projs.1.weight"))?,
                req_t(&format!("{p_eng}.key_projs.2.weight"))?,
                req_t(&format!("{p_eng}.key_projs.3.weight"))?,
            ];
            let value_proj = req_t(&format!("{p_eng}.value_proj.weight"))?;
            let mut eng_w_bytes = value_proj.bytes as u64;
            for kp in &key_projs {
                eng_w_bytes = eng_w_bytes.saturating_add(kp.bytes as u64);
            }
            engram_layer_bytes[il] = eng_w_bytes;
            engram_handles[il] = Some(EngramDevHandles {
                key_projs,
                value_proj,
                consts: EngramGpuConsts {
                    d_lnw,
                    d_kvb,
                    d_egate,
                    d_pre_gamma,
                    d_hcs,
                },
            });
        }
        stream.synchronize()?;
    }
    Ok((engram_layer_map, engram_handles, engram_layer_bytes))
}

fn build_layer_handles(
    cfg: &Hy4Config,
    trunk_map: &BTreeMap<String, TrunkDevTensor>,
    d_dsa_kv: &CudaBuffer,
    d_swa_kv: &CudaBuffer,
    dsa_layer_stride: usize,
    swa_layer_stride: usize,
    host_staged_embed: bool,
) -> Result<(Vec<LayerDevHandles>, Vec<u64>, HeadDevHandles), String> {
    let req_t = |k: &str| -> Result<TrunkDevTensor, String> {
        trunk_map
            .get(k)
            .copied()
            .ok_or_else(|| format!("missing GPU trunk tensor '{k}'"))
    };
    let req_hc = |p: &str, norm: &str| -> Result<HcTriple, String> {
        Ok(HcTriple {
            fn_ptr: req_t(&format!("{p}.hc_fn"))?.dev_ptr,
            scale_ptr: req_t(&format!("{p}.hc_scale"))?.dev_ptr,
            base_ptr: req_t(&format!("{p}.hc_base"))?.dev_ptr,
            norm_ptr: req_t(norm)?.dev_ptr,
        })
    };

    let mut dsa_layer_idx = vec![None; cfg.n_layers];
    let mut swa_layer_idx = vec![None; cfg.n_layers];
    let (mut d_c, mut s_c) = (0usize, 0usize);
    for il in 0..cfg.n_layers {
        if cfg.is_swa[il] {
            swa_layer_idx[il] = Some(s_c);
            s_c += 1;
        } else {
            dsa_layer_idx[il] = Some(d_c);
            d_c += 1;
        }
    }

    let mut layers = Vec::with_capacity(cfg.n_layers);
    let mut trunk_layer_bytes = Vec::with_capacity(cfg.n_layers);
    for il in 0..cfg.n_layers {
        let l_p = format!("model.layers.{il}");
        let pa = format!("{l_p}.self_attn");
        let pm = format!("{l_p}.mlp");
        let is_swa = cfg.is_swa[il];
        let nh = if is_swa { cfg.heads_swa } else { cfg.heads_sparse };
        let theta = (if is_swa { cfg.theta_swa } else { cfg.theta_sparse }) as f32;
        let kv_cache_ptr = if is_swa {
            let swa_i = swa_layer_idx[il]
                .ok_or_else(|| format!("missing SWA layer index for layer {il}"))?;
            d_swa_kv.as_device_ptr() + (swa_i * swa_layer_stride) as u64
        } else {
            let dsa_i = dsa_layer_idx[il]
                .ok_or_else(|| format!("missing DSA layer index for layer {il}"))?;
            d_dsa_kv.as_device_ptr() + (dsa_i * dsa_layer_stride) as u64
        };
        let kv_b = req_t(&format!("{pa}.kv_b_proj.weight"))?;
        let kv_b_code = if kv_b.format == WeightFormat::F32 {
            0
        } else {
            weight_fmt_to_sk(kv_b.format)? as i32
        };
        let (dense_gate, dense_up, dense_down, dense_post_norm_ptr) = if il == 0 {
            (
                Some(req_t(&format!("{pm}.gate_proj.weight"))?),
                Some(req_t(&format!("{pm}.up_proj.weight"))?),
                Some(req_t(&format!("{pm}.down_proj.weight"))?),
                req_t(&format!("{pm}.post_fc2_norm.weight"))?.dev_ptr,
            )
        } else {
            (None, None, None, 0)
        };
        let (
            router_gate,
            router_bias_ptr,
            routed_down,
            sh_gate,
            sh_up,
            sh_down,
            routed_up,
            combine_norm_ptr,
        ) = if il >= 1 {
            (
                Some(req_t(&format!("{pm}.gate.weight"))?),
                req_t(&format!("{pm}.gate.e_score_correction_bias"))?.dev_ptr,
                Some(req_t(&format!("{pm}.routed_expert_down_proj.weight"))?),
                Some(req_t(&format!("{pm}.shared_experts.gate_proj.weight"))?),
                Some(req_t(&format!("{pm}.shared_experts.up_proj.weight"))?),
                Some(req_t(&format!("{pm}.shared_experts.down_proj.weight"))?),
                Some(req_t(&format!("{pm}.routed_expert_up_proj.weight"))?),
                req_t(&format!("{pm}.combine_output_norm.weight"))?.dev_ptr,
            )
        } else {
            (None, 0, None, None, None, None, None, 0)
        };

        let q_a = req_t(&format!("{pa}.q_a_proj.weight"))?;
        let q_b = req_t(&format!("{pa}.q_b_proj.weight"))?;
        let linear_gate = req_t(&format!("{pa}.linear_gate.weight"))?;
        let kv_a = req_t(&format!("{pa}.kv_a_proj_with_mqa.weight"))?;
        let o_proj = req_t(&format!("{pa}.o_proj.weight"))?;
        let mut l_bytes = (q_a.bytes
            + q_b.bytes
            + linear_gate.bytes
            + kv_a.bytes
            + kv_b.bytes
            + o_proj.bytes) as u64;
        for opt_t in [
            dense_gate,
            dense_up,
            dense_down,
            router_gate,
            routed_down,
            sh_gate,
            sh_up,
            sh_down,
            routed_up,
        ] {
            if let Some(t) = opt_t {
                l_bytes = l_bytes.saturating_add(t.bytes as u64);
            }
        }
        trunk_layer_bytes.push(l_bytes);

        layers.push(LayerDevHandles {
            is_swa,
            nh,
            theta,
            kv_cache_ptr,
            attn_hc: req_hc(
                &format!("{l_p}.hc_attn_layer.hc_pre"),
                &format!("{l_p}.input_layernorm.weight"),
            )?,
            q_a,
            q_a_norm_ptr: req_t(&format!("{pa}.q_a_layernorm.weight"))?.dev_ptr,
            q_b,
            linear_gate,
            kv_a,
            kv_a_norm_ptr: req_t(&format!("{pa}.kv_a_layernorm.weight"))?.dev_ptr,
            kv_b,
            kv_b_code,
            sinks_ptr: req_t(&format!("{pa}.learnable_sink_param"))?.dev_ptr,
            o_proj,
            post_proj_norm_ptr: req_t(&format!("{pa}.post_proj_norm.weight"))?.dev_ptr,
            mlp_hc: req_hc(
                &format!("{l_p}.hc_mlp_layer.hc_pre"),
                &format!("{l_p}.post_attention_layernorm.weight"),
            )?,
            dense_gate,
            dense_up,
            dense_down,
            dense_post_norm_ptr,
            router_gate,
            router_bias_ptr,
            routed_down,
            sh_gate,
            sh_up,
            sh_down,
            routed_up,
            combine_norm_ptr,
        });
    }

    let embed_ptr = if host_staged_embed {
        0u64
    } else {
        req_t("model.embed_tokens.weight")?.dev_ptr
    };
    let head = HeadDevHandles {
        embed_ptr,
        hc_head: HcTriple {
            fn_ptr: req_t("model.hc_head.hc_head_fn")?.dev_ptr,
            scale_ptr: req_t("model.hc_head.hc_head_scale")?.dev_ptr,
            base_ptr: req_t("model.hc_head.hc_head_base")?.dev_ptr,
            norm_ptr: req_t("model.norm.weight")?.dev_ptr,
        },
        lm_head: req_t("lm_head.weight")?,
    };
    Ok((layers, trunk_layer_bytes, head))
}

fn init_dfly_state(
    weights: &Hy4Weights,
    ctx: &CudaContext,
    stream: &CudaStream,
    max_swa_rings: usize,
    n_swa_layers: usize,
    sb: usize,
) -> Result<DflyDevState, String> {
    let mut dfly_names: Vec<String> = weights
        .manifest
        .trunk_tensors
        .keys()
        .filter(|n| n.starts_with("model.dfly_layers."))
        .cloned()
        .collect();
    dfly_names.sort();
    if dfly_names.is_empty() {
        return Err("model lacks model.dfly_layers.* tensors for --draft dfly2".to_string());
    }
    let mut dfly_offsets: BTreeMap<String, (usize, usize, WeightFormat, usize, usize)> =
        BTreeMap::new();
    let mut dfly_cursor = 0usize;
    for name in &dfly_names {
        let tt = &weights.manifest.trunk_tensors[name];
        let aligned = (dfly_cursor + 255) & !255;
        let bytes = tt.bytes as usize;
        let (n, k) = match tt.shape.len() {
            2 => (tt.shape[0] as usize, tt.shape[1] as usize),
            1 => (tt.shape[0] as usize, 1),
            _ => (bytes, 1),
        };
        dfly_offsets.insert(name.clone(), (aligned, bytes, tt.format, n, k));
        dfly_cursor = aligned + bytes;
    }
    let d_dfly_weights = ctx.alloc_bytes(dfly_cursor.max(64))?;
    let dfly_base = d_dfly_weights.as_device_ptr();
    let mut dfly_map: BTreeMap<String, DevTensorDesc> = BTreeMap::new();
    for name in &dfly_names {
        let (_, src) = weights.trunk_tensor(name)?;
        let (off, bytes, format, n, k) = dfly_offsets[name];
        d_dfly_weights.upload_at_async(off, src, stream)?;
        dfly_map.insert(
            name.clone(),
            DevTensorDesc {
                dev_ptr: dfly_base + off as u64,
                bytes,
                format,
                n,
                k,
            },
        );
    }
    let req_d = |n: &str| -> Result<DevTensorDesc, String> { resolve_dfly_tensor(&dfly_map, &[n]) };
    let req_dl = |d: usize, s: &str| -> Result<DevTensorDesc, String> {
        let c = dfly_tensor_candidates(d, s);
        resolve_dfly_tensor(&dfly_map, &[c[0].as_str(), c[1].as_str()])
    };
    let mut dl_vec = Vec::with_capacity(DFLY_NUM_LAYERS);
    for d in 0..DFLY_NUM_LAYERS {
        let kv_b = req_dl(d, "self_attn.kv_b_proj.weight")?;
        let kv_b_code = if kv_b.format == WeightFormat::F32 {
            0
        } else {
            weight_fmt_to_sk(kv_b.format)? as i32
        };
        dl_vec.push(DflyLayerDevHandles {
            input_norm_ptr: req_dl(d, "input_layernorm.weight")?.dev_ptr,
            post_attn_norm_ptr: req_dl(d, "post_attention_layernorm.weight")?.dev_ptr,
            q_a: req_dl(d, "self_attn.q_a_proj.weight")?,
            q_a_norm_ptr: req_dl(d, "self_attn.q_a_layernorm.weight")?.dev_ptr,
            q_b: req_dl(d, "self_attn.q_b_proj.weight")?,
            kv_a: req_dl(d, "self_attn.kv_a_proj_with_mqa.weight")?,
            kv_a_norm_ptr: req_dl(d, "self_attn.kv_a_layernorm.weight")?.dev_ptr,
            kv_b,
            kv_b_code,
            linear_gate: req_dl(d, "self_attn.linear_gate.weight")?,
            o_proj: req_dl(d, "self_attn.o_proj.weight")?,
            post_proj_norm_ptr: req_dl(d, "self_attn.post_proj_norm.weight")?.dev_ptr,
            sinks_ptr: req_dl(d, "self_attn.learnable_sink_param")?.dev_ptr,
            mlp_gate: req_dl(d, "mlp.gate_proj.weight")?,
            mlp_up: req_dl(d, "mlp.up_proj.weight")?,
            mlp_down: req_dl(d, "mlp.down_proj.weight")?,
        });
    }
    let dl_arr: [DflyLayerDevHandles; DFLY_NUM_LAYERS] = dl_vec
        .try_into()
        .map_err(|_| "dfly layer count mismatch".to_string())?;

    let d_h = ctx.alloc_bytes(DFLY_BMAX * DFLY_HIDDEN * 4)?;
    let d_hf = ctx.alloc_bytes(DFLY_BMAX * DFLY_HIDDEN * 4)?;
    let d_hcin = ctx.alloc_bytes(2 * DFLY_HIDDEN * 4)?;
    let d_ec = ctx.alloc_bytes(DFLY_HIDDEN * 4)?;
    let d_hcorr = ctx.alloc_bytes(DFLY_HIDDEN * 4)?;
    let d_draft_kv = ctx.alloc_bytes(DFLY_NUM_LAYERS * DFLY_BMAX * sb)?;
    let d_draft_slots = ctx.alloc_bytes(DFLY_BMAX * 4)?;
    let slot_init: [i32; DFLY_BMAX] = [0, 1, 2, 3, 4, 5, 6, 7];
    d_draft_slots.upload_async(&slot_init, stream)?;
    let d_conf = ctx.alloc_bytes(4)?;
    let d_h_slots = ctx.alloc_bytes(max_swa_rings * DFLY_HIDDEN * 4)?;
    let d_swa_backup = ctx.alloc_bytes(n_swa_layers.max(1) * DFLY_KMAX * sb)?;
    let d_swa_snap_slots = ctx.alloc_bytes(DFLY_KMAX * 4)?;
    let d_cand = ctx.alloc_bytes(DFLY_KMAX * DFLY_TOPN_CANDS * 4)?;
    let d_cscore = ctx.alloc_bytes(DFLY_TOPN_CANDS * 4)?;
    let h_cand = ctx.alloc_pinned_bytes(DFLY_KMAX * DFLY_TOPN_CANDS * 4)?;
    let h_cscore = ctx.alloc_pinned_bytes(DFLY_TOPN_CANDS * 4)?;
    let h_conf = ctx.alloc_pinned_bytes(4)?;
    stream.synchronize()?;

    let dfly_vram = d_dfly_weights.bytes()
        + d_h.bytes()
        + d_hf.bytes()
        + d_hcin.bytes()
        + d_ec.bytes()
        + d_hcorr.bytes()
        + d_draft_kv.bytes()
        + d_draft_slots.bytes()
        + d_conf.bytes()
        + d_h_slots.bytes()
        + d_swa_backup.bytes()
        + d_swa_snap_slots.bytes()
        + d_cand.bytes()
        + d_cscore.bytes();

    Ok(DflyDevState {
        _d_weights: d_dfly_weights,
        vram_bytes: dfly_vram,
        mtp_enorm_ptr: req_d("model.dfly_layers.mtp_fusion.enorm.weight")?.dev_ptr,
        mtp_hnorm_ptr: req_d("model.dfly_layers.mtp_fusion.hnorm.weight")?.dev_ptr,
        mtp_eh_proj: req_d("model.dfly_layers.mtp_fusion.eh_proj.weight")?,
        mtp_gate_ptr: req_d("model.dfly_layers.mtp_fusion.gate")?.dev_ptr,
        layers: dl_arr,
        final_norm_ptr: req_d("model.dfly_layers.final_norm.weight")?.dev_ptr,
        hc_hidden_norm_ptr: req_d("model.dfly_layers.hidden_correction.hidden_norm.weight")?
            .dev_ptr,
        hc_embed_norm_ptr: req_d("model.dfly_layers.hidden_correction.embed_norm.weight")?.dev_ptr,
        hc_gate: req_d("model.dfly_layers.hidden_correction.gate_proj.weight")?,
        hc_up: req_d("model.dfly_layers.hidden_correction.up_proj.weight")?,
        hc_down: req_d("model.dfly_layers.hidden_correction.down_proj.weight")?,
        conf_w_ptr: req_d("model.dfly_layers.confidence_head.proj.weight")?.dev_ptr,
        conf_b_ptr: req_d("model.dfly_layers.confidence_head.proj.bias")?.dev_ptr,
        d_h,
        d_hf,
        d_hcin,
        d_ec,
        d_hcorr,
        d_draft_kv,
        d_draft_slots,
        d_conf,
        d_h_slots,
        has_hidden: vec![false; max_swa_rings],
        d_swa_backup,
        d_swa_snap_slots,
        d_cand,
        d_cscore,
        h_cand,
        h_cscore,
        h_conf,
    })
}

fn pin_host_arenas(
    weights: &Hy4Weights,
    ctx: &CudaContext,
) -> (bool, Vec<(usize, usize)>, Vec<CudaHostRegistration>) {
    let t_pin = Instant::now();
    let ranges = weights.arena.raw_arena_ranges();
    let mut arena_pins: Vec<CudaHostRegistration> = Vec::with_capacity(ranges.len());
    let mut pinned_ranges: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    let mut pinned_bytes = 0usize;
    let mut arena_pinned = !ranges.is_empty();
    for (ptr, len) in ranges {
        match ctx.register_host_memory(ptr, len) {
            Ok(reg) => {
                pinned_bytes += len;
                pinned_ranges.push((ptr as usize, ptr as usize + len));
                arena_pins.push(reg);
            }
            Err(e) if len > (2usize << 30) => {
                let chunk = 2usize << 30;
                let mut off = 0usize;
                let mut chunk_ok = true;
                while off < len {
                    let sub = ((len - off).min(chunk) + 4095) & !4095;
                    // SAFETY: off < len stays within the mapped arena slab starting at ptr.
                    let p = unsafe { ptr.add(off) };
                    match ctx.register_host_memory(p, sub) {
                        Ok(reg) => {
                            pinned_bytes += sub;
                            pinned_ranges.push((p as usize, p as usize + sub));
                            arena_pins.push(reg);
                        }
                        Err(ce) => {
                            eprintln!(
                                "[ti-hy4] host pinning disabled (fallback to staged copy): {ce}"
                            );
                            arena_pins.clear();
                            pinned_ranges.clear();
                            arena_pinned = false;
                            pinned_bytes = 0;
                            chunk_ok = false;
                            break;
                        }
                    }
                    off += (len - off).min(chunk);
                }
                let _ = e;
                if !chunk_ok {
                    break;
                }
            }
            Err(e) => {
                eprintln!("[ti-hy4] host pinning disabled (fallback to staged copy): {e}");
                arena_pins.clear();
                pinned_ranges.clear();
                arena_pinned = false;
                pinned_bytes = 0;
                break;
            }
        }
    }
    if arena_pinned {
        eprintln!(
            "[ti-hy4] cuMemHostRegister pinned {:.2} GiB across {} slabs in {:.2}s",
            pinned_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            arena_pins.len(),
            t_pin.elapsed().as_secs_f64()
        );
    }
    (arena_pinned, pinned_ranges, arena_pins)
}

impl Hy4GpuRuntime {
    pub fn load(
        strata_path: &Path,
        engram_path: Option<&Path>,
        mmap_experts: bool,
        threads: usize,
        vram_experts_mib: usize,
        max_kv_tokens: usize,
        kv_dtype: KvDtype,
        max_swa_slots: usize,
    ) -> Result<Self, String> {
        Self::load_with_options(
            strata_path,
            engram_path,
            GpuRuntimeOptions {
                mmap_experts,
                threads,
                vram_experts_mib,
                max_kv_tokens,
                kv_dtype,
                max_swa_slots,
                ..Default::default()
            },
        )
    }

    pub fn load_with_options(
        strata_path: &Path,
        engram_path: Option<&Path>,
        opts: GpuRuntimeOptions,
    ) -> Result<Self, String> {
        validate_options(&opts)?;
        let deterministic = parse_deterministic_env()?;
        let weights = Hy4Weights::open(strata_path, opts.mmap_experts, None, opts.threads)?;
        let engram = match engram_path {
            Some(ep) => Some(EngramRuntime::open(ep, &weights.sf)?),
            None => None,
        };
        let moe_pool = FastMoePool::new(opts.threads);
        let cfg = weights.cfg().clone();

        let ctx = CudaContext::new(0)?;
        let dev = ctx.device_info(0)?;
        if dev.cc_major < 7 || (dev.cc_major == 7 && dev.cc_minor < 5) {
            return Err(format!(
                "GPU {} compute cap {}.{} < 7.5",
                dev.name, dev.cc_major, dev.cc_minor
            ));
        }
        let stream = ctx.new_stream()?;
        let stream_d2h = ctx.new_stream()?;
        let stream_vprom = ctx.new_stream()?;
        let stream_pcie = ctx.new_stream()?;
        let ev_router_ready = ctx.new_event()?;
        let ev_d2h_done = ctx.new_event()?;
        let ev_zcpu_ready = ctx.new_event()?;
        let ev_tasks_ready = ctx.new_event()?;
        let cublas = CublasHandle::new().ok();
        let has_cublas = cublas.is_some();

        let kernels = Kernels::load(&ctx)?;
        let embed_row_bytes = (cfg.hidden / 256) * 262;
        let embed_host_table = match weights.trunk_tensor("model.embed_tokens.weight") {
            Ok((tt, raw))
                if tt.format == WeightFormat::S8K
                    && (cfg.hidden & 255) == 0
                    && embed_row_bytes > 0
                    && embed_row_bytes <= HY4_D * 4
                    && raw.len() == cfg.vocab * embed_row_bytes =>
            {
                Some(raw.to_vec())
            }
            _ => None,
        };
        let host_staged_embed = embed_host_table.is_some();
        let required_trunk =
            required_gpu_trunk_tensors(&weights, &cfg, engram.is_some(), host_staged_embed);
        let (d_trunk, trunk_map, max_w_f16_elems) =
            upload_trunk_tensors(&weights, &required_trunk, &ctx, &stream)?;

        let max_dsa_blocks = (opts.max_kv_tokens + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
        let max_swa_rings = opts.max_swa_slots.max(1);
        let mut kv_pool = PagedKvPool::new(
            cfg.is_swa.clone(),
            cfg.window,
            opts.kv_dtype,
            max_dsa_blocks,
            max_swa_rings,
        );
        kv_pool.set_require_swa_snapshots(true);
        let sb = opts.kv_dtype.slot_bytes();
        let dsa_layer_stride = max_dsa_blocks * KV_BLOCK_SIZE * sb;
        let swa_layer_stride = max_swa_rings * cfg.window * sb;
        let d_dsa_kv = ctx.alloc_bytes((kv_pool.n_dsa_layers * dsa_layer_stride).max(64))?;
        let d_swa_kv = ctx.alloc_bytes((kv_pool.n_swa_layers * swa_layer_stride).max(64))?;

        let (engram_layer_map, engram_handles, engram_layer_bytes) = build_engram_handles(
            &weights,
            &cfg,
            engram.is_some(),
            &trunk_map,
            &ctx,
            &stream,
        )?;
        let (layers, trunk_layer_bytes, mut head) = build_layer_handles(
            &cfg,
            &trunk_map,
            &d_dsa_kv,
            &d_swa_kv,
            dsa_layer_stride,
            swa_layer_stride,
            host_staged_embed,
        )?;

        let max_k = 16_384usize;
        let max_chunk = opts.prefill_chunk.clamp(ATTN_SUBCHUNK, MAX_PREFILL_CHUNK);
        let inter0 = layers
            .first()
            .and_then(|l| l.dense_gate)
            .ok_or_else(|| "missing layer 0 dense_gate tensor".to_string())?
            .n;
        let max_nh = cfg.heads_swa.max(cfg.heads_sparse);
        let prefill_layout = PrefillAttnLayout::new(max_nh);
        let mlp_elems = (ATTN_SUBCHUNK * inter0.max(HY4_D).max(DFLY_MLP_INTER))
            .max(max_chunk * HY4_D);
        let x_f16_elems = (ATTN_SUBCHUNK * max_k).max(max_chunk * HY4_D);

        let d_w_f16 = ctx.alloc_bytes(max_w_f16_elems * 2)?;
        let d_x_f16 = ctx.alloc_bytes(x_f16_elems * 2)?;

        let d_ids = ctx.alloc_bytes(max_chunk * 4)?;
        let d_pos = ctx.alloc_bytes(max_chunk * 4)?;
        let d_phys_dsa = ctx.alloc_bytes(max_chunk * 4)?;
        let d_phys_swa = ctx.alloc_bytes(max_chunk * 4)?;
        let d_block_tables = ctx.alloc_bytes(ATTN_SUBCHUNK * max_dsa_blocks.max(1) * 4)?;
        let d_swa_rings = ctx.alloc_bytes(max_chunk * 4)?;
        let d_seq_lens = ctx.alloc_bytes(max_chunk * 4)?;
        let d_swa_stage = ctx.alloc_bytes(ATTN_SUBCHUNK * sb)?;
        let d_swa_stage_slots = ctx.alloc_bytes(ATTN_SUBCHUNK * 4)?;
        let swa_stage_slot_ids: Vec<i32> = (0..ATTN_SUBCHUNK as i32).collect();
        d_swa_stage_slots.upload_async(&swa_stage_slot_ids, &stream)?;

        let d_x = ctx.alloc_bytes(max_chunk * cfg.hc_mult * cfg.hidden * 4)?;
        let d_x_logits = ctx.alloc_bytes(MAX_LOGIT_ROWS * cfg.hc_mult * cfg.hidden * 4)?;
        let d_cur = ctx.alloc_bytes(max_chunk * cfg.hidden * 4)?;
        let d_post = ctx.alloc_bytes(max_chunk * cfg.hc_mult * 4)?;
        let d_q_a = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.q_lora.max(DFLY_Q_LORA) * 4)?;
        let d_qr = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.q_lora.max(DFLY_Q_LORA) * 4)?;
        let d_q_b = ctx.alloc_bytes(ATTN_SUBCHUNK * max_nh * 256 * 4)?;
        let d_gate = ctx.alloc_bytes(ATTN_SUBCHUNK * max_nh * 256 * 4)?;
        let d_kv_a = ctx.alloc_bytes(ATTN_SUBCHUNK * 576 * 4)?;
        let d_kv_b_f32 = ctx.alloc_bytes(if has_cublas {
            prefill_layout.total_bytes
        } else {
            (max_nh * 448 * 512 * 4).max(prefill_layout.total_bytes)
        })?;
        let d_qa_bytes = (ATTN_SUBCHUNK * max_nh * 576 * 4)
            .max(5 * ATTN_SUBCHUNK * cfg.hidden * 4)
            .max(prefill_layout.qa_scratch_bytes);
        let d_qa = ctx.alloc_bytes(d_qa_bytes)?;
        let d_ctx = ctx.alloc_bytes(ATTN_SUBCHUNK * max_nh * 512 * 4)?;
        let d_o_proj = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.hidden * 4)?;

        let q8_elems = (8 * max_k).max(ATTN_SUBCHUNK * HY4_D);
        let d_q12 = ctx.alloc_bytes(q8_elems * 2)?;
        let d_ds4 = ctx.alloc_bytes((q8_elems / 64) * 16)?;

        let d_eng_raw = ctx.alloc_bytes(ATTN_SUBCHUNK * ENGRAM_COLS * ENGRAM_ROW_BYTES)?;
        let d_eng_valid = ctx.alloc_bytes(ATTN_SUBCHUNK * ENGRAM_COLS)?;
        let d_eng_er = ctx.alloc_bytes(ATTN_SUBCHUNK * 1536 * 4)?;

        let d_mlp_g = ctx.alloc_bytes(mlp_elems * 4)?;
        let d_mlp_u = ctx.alloc_bytes(mlp_elems * 4)?;
        let d_mlp_h = ctx.alloc_bytes(mlp_elems * 4)?;
        let d_router_logits = ctx.alloc_bytes(ATTN_SUBCHUNK * HY4_E * 4)?;
        let d_eids = ctx.alloc_bytes(max_chunk * HY4_TOPK * 4)?;
        let d_ew = ctx.alloc_bytes(max_chunk * HY4_TOPK * 4)?;
        let d_z_in = ctx.alloc_bytes(max_chunk * HY4_D * 4)?;
        let d_z_out = ctx.alloc_bytes(max_chunk * HY4_D * 4)?;
        let d_z_cpu = ctx.alloc_bytes(max_chunk * HY4_D * 4)?;
        let d_y_pairs = ctx.alloc_bytes((ATTN_SUBCHUNK * HY4_TOPK).max(max_chunk) * HY4_D * 4)?;
        let d_pos_of = ctx.alloc_bytes(ATTN_SUBCHUNK * HY4_TOPK * 4)?;
        let d_f2 = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.hidden * 4)?;
        let d_f3m = ctx.alloc_bytes(max_chunk * cfg.hidden * 4)?;
        let d_logits = ctx.alloc_bytes(MAX_LOGIT_ROWS * cfg.vocab * 4)?;
        let d_argmax = ctx.alloc_bytes(MAX_LOGIT_ROWS * 4)?;
        assert_eq!(std::mem::size_of::<GpuMoeTask>(), 48);
        let d_gpu_tok_idx = ctx.alloc_bytes(max_chunk * HY4_TOPK * 4)?;
        let d_gpu_tok_w = ctx.alloc_bytes(max_chunk * HY4_TOPK * 4)?;
        let d_hc_partials = ctx.alloc_bytes(MAX_LOGIT_ROWS * HC_PRE_SPLITS * 9 * 4)?;
        let d_moe_tasks = ctx.alloc_bytes(MAX_GPU_MOE_TASKS * std::mem::size_of::<GpuMoeTask>())?;
        let d_moe_pair_task = ctx.alloc_bytes(ATTN_SUBCHUNK * 4)?;

        let h_ids = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_pos = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_phys_dsa = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_phys_swa = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_block_tables = ctx.alloc_pinned_bytes(ATTN_SUBCHUNK * max_dsa_blocks.max(1) * 4)?;
        let h_swa_rings = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_seq_lens = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_eng_raw = ctx.alloc_pinned_bytes(max_chunk * ENGRAM_COLS * ENGRAM_ROW_BYTES)?;
        let h_eng_valid = ctx.alloc_pinned_bytes(max_chunk * ENGRAM_COLS)?;
        let h_eids = ctx.alloc_pinned_bytes(max_chunk * HY4_TOPK * 4)?;
        let h_ew = ctx.alloc_pinned_bytes(max_chunk * HY4_TOPK * 4)?;
        let h_z_in = ctx.alloc_pinned_bytes(max_chunk * HY4_D * 4)?;
        let h_z_cpu = ctx.alloc_pinned_bytes(max_chunk * HY4_D * 4)?;
        let h_pos_of = ctx.alloc_pinned_bytes(ATTN_SUBCHUNK * HY4_TOPK * 4)?;
        let h_gpu_tok_idx = ctx.alloc_pinned_bytes(max_chunk * HY4_TOPK * 4)?;
        let h_gpu_tok_w = ctx.alloc_pinned_bytes(max_chunk * HY4_TOPK * 4)?;
        let h_moe_tasks =
            ctx.alloc_pinned_bytes(MAX_GPU_MOE_TASKS * std::mem::size_of::<GpuMoeTask>())?;
        let h_moe_pair_task = ctx.alloc_pinned_bytes(ATTN_SUBCHUNK * 4)?;
        let h_logits = ctx.alloc_pinned_bytes(MAX_LOGIT_ROWS * cfg.vocab * 4)?;
        let h_embed_stage = if host_staged_embed {
            let iota_ids: Vec<i32> = (0..max_chunk as i32).collect();
            d_ids.upload_async(&iota_ids, &stream)?;
            stream.synchronize()?;
            head.embed_ptr = d_z_cpu.as_device_ptr();
            Some(ctx.alloc_pinned_bytes(max_chunk * embed_row_bytes)?)
        } else {
            None
        };

        let scratch_bytes = d_w_f16.bytes()
            + d_x_f16.bytes()
            + d_swa_stage.bytes()
            + d_x.bytes()
            + d_x_logits.bytes()
            + d_cur.bytes()
            + d_q_b.bytes()
            + d_gate.bytes()
            + d_kv_b_f32.bytes()
            + d_qa.bytes()
            + d_ctx.bytes()
            + d_mlp_g.bytes()
            + d_mlp_u.bytes()
            + d_mlp_h.bytes()
            + d_z_in.bytes()
            + d_z_out.bytes()
            + d_z_cpu.bytes()
            + d_f3m.bytes()
            + d_gpu_tok_idx.bytes()
            + d_gpu_tok_w.bytes()
            + d_y_pairs.bytes()
            + d_logits.bytes()
            + 64 * 1024 * 1024;

        let dfly = if opts.draft_mode == DraftMode::Dfly2 {
            Some(init_dfly_state(
                &weights,
                &ctx,
                &stream,
                max_swa_rings,
                kv_pool.n_swa_layers,
                sb,
            )?)
        } else {
            None
        };
        let dfly_weight_bytes = dfly.as_ref().map_or(0, |d| d._d_weights.bytes() as u64);
        let dfly_vram_bytes = dfly.as_ref().map_or(0, |d| d.vram_bytes);
        let base_vram =
            d_trunk.bytes() + d_dsa_kv.bytes() + d_swa_kv.bytes() + scratch_bytes + dfly_vram_bytes;
        if base_vram > VRAM_HARD_CAP_BYTES {
            return Err(format!(
                "base VRAM {:.2} GiB exceeds {:.2} GiB watchdog cap",
                base_vram as f64 / (1024.0 * 1024.0 * 1024.0),
                VRAM_HARD_CAP_BYTES as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }

        let moe_layers = cfg.n_layers - 1;
        let mut vram_experts: Vec<Option<GpuExpertEntry>> = Vec::with_capacity(moe_layers * HY4_E);
        for _ in 0..(moe_layers * HY4_E) {
            vram_experts.push(None);
        }
        let mut max_expert_body = 0usize;
        for ml in 0..moe_layers {
            for eid in 0..HY4_E {
                if let Some((meta, _)) = weights.arena.expert(ml, eid) {
                    max_expert_body = max_expert_body.max(meta.body_bytes);
                }
            }
        }
        let pcie_slot_bytes = ((max_expert_body.max(4096) + 4095) & !4095).min(12usize << 20);
        let d_pcie_scratch = [
            ctx.alloc_bytes(pcie_slot_bytes)?,
            ctx.alloc_bytes(pcie_slot_bytes)?,
        ];
        let h_pcie_stage = [
            ctx.alloc_pinned_bytes(pcie_slot_bytes)?,
            ctx.alloc_pinned_bytes(pcie_slot_bytes)?,
        ];
        let ev_pcie_h2d_done = [ctx.new_event()?, ctx.new_event()?];
        let ev_pcie_ready = [ctx.new_event()?, ctx.new_event()?];
        let ev_pcie_done = [ctx.new_event()?, ctx.new_event()?];
        ev_pcie_h2d_done[0].record(&stream_pcie)?;
        ev_pcie_h2d_done[1].record(&stream_pcie)?;
        ev_pcie_done[0].record(&stream)?;
        ev_pcie_done[1].record(&stream)?;
        let pcie_vram_bytes = d_pcie_scratch[0].bytes() + d_pcie_scratch[1].bytes();

        let (arena_pinned, pinned_ranges, arena_pins) = pin_host_arenas(&weights, &ctx);

        let mut d_vram_experts: Option<CudaBuffer> = None;
        let mut vram_experts_loaded = 0usize;
        let mut expert_vram_bytes = pcie_vram_bytes;
        let mut vcache = AdaptiveVcache::new(moe_layers, 0, 0, 0);
        vcache.decay = opts.vcache_decay.clamp(0.5, 0.99999);
        let mut vprom_ring: Vec<VpromSlot> = Vec::new();

        if opts.vram_experts_mib > 0 {
            let max_headroom =
                VRAM_HARD_CAP_BYTES.saturating_sub(base_vram + pcie_vram_bytes + 104 * 1024 * 1024);
            let budget = (opts.vram_experts_mib * 1024 * 1024).min(max_headroom);
            if budget > 8 * 1024 * 1024 {
                let mut candidates: Vec<(usize, usize, usize, usize, SkCode, SkCode)> = Vec::new();
                for ml in 0..moe_layers {
                    for eid in 0..HY4_E {
                        if let Some((meta, _)) = weights.arena.expert(ml, eid) {
                            candidates.push((
                                ml,
                                eid,
                                meta.body_bytes,
                                meta.dn_off,
                                meta.gu_code,
                                meta.dn_code,
                            ));
                        }
                    }
                }
                let mut ordered_pairs: Vec<(usize, usize)> = Vec::new();
                let mut profile_counts: Option<Vec<u64>> = None;
                if let Some(ref prof_path) = opts.expert_profile_path {
                    let counts = load_expert_profile(prof_path)?;
                    let mut ranked: Vec<(u64, usize, usize, usize)> = candidates
                        .iter()
                        .map(|&(ml, eid, body_bytes, _, _, _)| {
                            let c = counts.get(ml * HY4_E + eid).copied().unwrap_or(0);
                            (c, body_bytes, ml, eid)
                        })
                        .collect();
                    ranked.sort_by(|a, b| {
                        b.0.cmp(&a.0)
                            .then_with(|| a.1.cmp(&b.1))
                            .then_with(|| a.2.cmp(&b.2))
                            .then_with(|| a.3.cmp(&b.3))
                    });
                    ordered_pairs = ranked.into_iter().map(|(_, _, ml, eid)| (ml, eid)).collect();
                    profile_counts = Some(counts);
                } else {
                    let vorder = weights.sf.vram_load_order();
                    if !vorder.is_empty() && vorder.len() == moe_layers * HY4_E {
                        let mut pairs: Vec<(u16, usize, usize)> = vorder
                            .iter()
                            .enumerate()
                            .map(|(i, &ord)| (ord, i / HY4_E, i % HY4_E))
                            .collect();
                        pairs.sort_by_key(|p| p.0);
                        ordered_pairs = pairs.into_iter().map(|(_, ml, eid)| (ml, eid)).collect();
                    } else {
                        for eid in 0..HY4_E {
                            for ml in 0..moe_layers {
                                ordered_pairs.push((ml, eid));
                            }
                        }
                    }
                }

                let vcache_frac = opts.vcache_frac.clamp(0.0, 0.85);
                let static_budget = if vcache_frac > 0.0 {
                    ((budget as f64) * (1.0 - vcache_frac as f64)) as usize
                } else {
                    budget
                };

                let mut selected: Vec<(usize, usize, usize, usize, SkCode, SkCode)> = Vec::new();
                let mut is_static = vec![false; moe_layers * HY4_E];
                let mut used = 0usize;
                for &(ml, eid) in &ordered_pairs {
                    if let Some((meta, _)) = weights.arena.expert(ml, eid) {
                        let aligned = (used + 255) & !255;
                        if aligned + meta.body_bytes <= static_budget {
                            selected.push((
                                ml,
                                eid,
                                aligned,
                                meta.dn_off,
                                meta.gu_code,
                                meta.dn_code,
                            ));
                            is_static[ml * HY4_E + eid] = true;
                            used = aligned + meta.body_bytes;
                        }
                    }
                }

                let vcache_base = align4k(used);
                let mut vcache_plan: Vec<(usize, usize, usize, usize, usize, SkCode, SkCode)> =
                    Vec::new();
                let mut total_buf_bytes = used;
                if vcache_frac > 0.0 && budget > vcache_base {
                    let vcache_budget = budget - vcache_base;
                    let mut class_weights: BTreeMap<usize, f64> = BTreeMap::new();
                    let mut total_non_static_w = 0.0f64;
                    for &(ml, eid) in &ordered_pairs {
                        let idx = ml * HY4_E + eid;
                        if is_static[idx] {
                            continue;
                        }
                        if let Some((meta, _)) = weights.arena.expert(ml, eid) {
                            let cap = align4k(meta.body_bytes);
                            if cap > 0 {
                                let w = profile_counts
                                    .as_ref()
                                    .and_then(|c| c.get(idx).copied())
                                    .map(|c| (c.max(1) as f64) * (cap as f64))
                                    .unwrap_or(cap as f64);
                                *class_weights.entry(cap).or_insert(0.0) += w;
                                total_non_static_w += w;
                            }
                        }
                    }
                    let mut is_vcache = vec![false; moe_layers * HY4_E];
                    let mut cursor = vcache_base;
                    if total_non_static_w > 0.0 {
                        for (&cap, &cw) in &class_weights {
                            let floor_bytes = ((vcache_budget as f64)
                                * 0.15
                                * (cw / total_non_static_w))
                                as usize;
                            let floor_slots = (floor_bytes / cap).max(1);
                            let mut taken = 0usize;
                            for &(ml, eid) in &ordered_pairs {
                                if taken >= floor_slots || cursor + cap > budget {
                                    break;
                                }
                                let idx = ml * HY4_E + eid;
                                if is_static[idx] || is_vcache[idx] {
                                    continue;
                                }
                                if let Some((meta, _)) = weights.arena.expert(ml, eid) {
                                    if align4k(meta.body_bytes) == cap {
                                        vcache_plan.push((
                                            ml,
                                            eid,
                                            cursor,
                                            cap,
                                            meta.dn_off,
                                            meta.gu_code,
                                            meta.dn_code,
                                        ));
                                        is_vcache[idx] = true;
                                        cursor += cap;
                                        taken += 1;
                                    }
                                }
                            }
                        }
                        for &(ml, eid) in &ordered_pairs {
                            let idx = ml * HY4_E + eid;
                            if is_static[idx] || is_vcache[idx] {
                                continue;
                            }
                            if let Some((meta, _)) = weights.arena.expert(ml, eid) {
                                let cap = align4k(meta.body_bytes);
                                if cap > 0 && cursor + cap <= budget {
                                    vcache_plan.push((
                                        ml,
                                        eid,
                                        cursor,
                                        cap,
                                        meta.dn_off,
                                        meta.gu_code,
                                        meta.dn_code,
                                    ));
                                    is_vcache[idx] = true;
                                    cursor += cap;
                                }
                            }
                        }
                    }
                    if !vcache_plan.is_empty() {
                        total_buf_bytes = cursor;
                    }
                }

                if total_buf_bytes > 0 {
                    let buf = ctx.alloc_bytes(total_buf_bytes)?;
                    for (ml, eid, aligned, dn_off, gu_code, dn_code) in selected {
                        if let Some((_, body)) = weights.arena.expert(ml, eid) {
                            buf.upload_at_async(aligned, body, &stream)?;
                            vram_experts[ml * HY4_E + eid] = Some(GpuExpertEntry {
                                dev_offset: aligned,
                                dn_off,
                                gu_code,
                                dn_code,
                                vcache_slot: -1,
                            });
                            vram_experts_loaded += 1;
                        }
                    }

                    let slot_offsets: Vec<usize> =
                        vcache_plan.iter().map(|p| p.2).collect();
                    let slot_caps: Vec<usize> = vcache_plan.iter().map(|p| p.3).collect();
                    let max_slot_cap = slot_caps.iter().copied().max().unwrap_or(0);
                    vcache = AdaptiveVcache::new_with_slots(
                        moe_layers,
                        slot_offsets,
                        slot_caps,
                        vcache_base,
                    );
                    vcache.decay = opts.vcache_decay.clamp(0.5, 0.99999);
                    let mut layer_max = vec![1.0f32; moe_layers];
                    if let Some(ref counts) = profile_counts {
                        for (ml, lm) in layer_max.iter_mut().enumerate() {
                            let start = ml * HY4_E;
                            let end = (start + HY4_E).min(counts.len());
                            if start < end {
                                *lm = counts[start..end].iter().copied().max().unwrap_or(1).max(1)
                                    as f32;
                            }
                        }
                    }
                    for (slot, (ml, eid, dev_off, _cap, dn_off, gu_code, dn_code)) in
                        vcache_plan.into_iter().enumerate()
                    {
                        if let Some((_, body)) = weights.arena.expert(ml, eid) {
                            buf.upload_at_async(dev_off, body, &stream)?;
                            vram_experts[ml * HY4_E + eid] = Some(GpuExpertEntry {
                                dev_offset: dev_off,
                                dn_off,
                                gu_code,
                                dn_code,
                                vcache_slot: slot as i32,
                            });
                            vcache.slots[slot] = VcacheSlotState::Ready { ml, eid };
                            if let Some(ref counts) = profile_counts {
                                let norm = (counts.get(ml * HY4_E + eid).copied().unwrap_or(0)
                                    as f32)
                                    / layer_max[ml];
                                vcache.seed_expert(ml, eid, 0.35 + 0.65 * norm, 1);
                            } else {
                                vcache.seed_expert(ml, eid, 0.5, 1);
                            }
                            vram_experts_loaded += 1;
                        }
                    }
                    if vcache.n_slots > 0 {
                        let ring_len = if arena_pinned {
                            VPROM_RING_PINNED
                        } else {
                            VPROM_RING
                        };
                        for _ in 0..ring_len {
                            let h_stage = if arena_pinned {
                                None
                            } else {
                                Some(ctx.alloc_pinned_bytes(max_slot_cap.max(4096))?)
                            };
                            vprom_ring.push(VpromSlot {
                                h_stage,
                                ev_evict_safe: ctx.new_event()?,
                                ev_done: ctx.new_event()?,
                                pending: None,
                            });
                        }
                    }

                    stream.synchronize()?;
                    expert_vram_bytes = pcie_vram_bytes + total_buf_bytes;
                    d_vram_experts = Some(buf);
                }
            }
        }

        stream.synchronize()?;
        let pcie_miss_frac = if opts.pcie_miss_frac < 0.0 {
            0.0
        } else {
            opts.pcie_miss_frac.clamp(0.0, 1.0)
        };
        vcache.set_deterministic(deterministic);
        let total_vram_bytes = base_vram + expert_vram_bytes;

        Ok(Self {
            weights,
            engram,
            moe_pool,
            kv_pool,
            prec: AttnPrecision::default(),
            use_cuda_graphs: opts.use_cuda_graphs,
            prefill_chunk: opts.prefill_chunk.clamp(1, max_chunk),
            max_chunk,
            prefill_cpu_frac: opts.prefill_cpu_frac.clamp(0.0, 1.0),
            has_cublas,
            moe_hi: opts.moe_hi,
            dfly_max_k: opts.dfly_max_k.clamp(1, DFLY_KMAX),
            total_vram_bytes,
            vram_experts_loaded,
            last_profile: StepProfile::default(),
            total_profile: StepProfile::default(),
            decode_graphs: BTreeMap::new(),
            dfly_graphs: BTreeMap::new(),
            cublas,
            stream,
            stream_d2h,
            stream_vprom,
            stream_pcie,
            ev_router_ready,
            ev_d2h_done,
            ev_zcpu_ready,
            ev_tasks_ready,
            kernels,
            _d_trunk: d_trunk,
            layers,
            engram_handles,
            head,
            engram_layer_map,
            _d_dsa_kv: d_dsa_kv,
            d_swa_kv,
            swa_layer_stride,
            swa_slot_bytes: sb,
            d_swa_stage,
            d_swa_stage_slots,
            d_vram_experts,
            vram_experts,
            vcache,
            vprom_ring,
            vprom_cursor: 0,
            d_pcie_scratch,
            h_pcie_stage,
            ev_pcie_h2d_done,
            ev_pcie_ready,
            ev_pcie_done,
            pcie_miss_frac,
            vcache_max_swaps: opts.vcache_max_swaps,
            pending_d2d_promotes: Vec::with_capacity(VPROM_MAX_PER_LAYER * 2),
            max_w_f16_elems,
            prefill_layout,
            d_w_f16,
            d_x_f16,
            d_ids,
            d_pos,
            d_phys_dsa,
            d_phys_swa,
            d_block_tables,
            d_swa_rings,
            d_seq_lens,
            d_x,
            d_x_logits,
            d_cur,
            d_post,
            d_q_a,
            d_qr,
            d_q_b,
            d_gate,
            d_kv_a,
            d_kv_b_f32,
            d_qa,
            d_ctx,
            d_o_proj,
            d_q12,
            d_ds4,
            d_eng_raw,
            d_eng_valid,
            d_eng_er,
            d_mlp_g,
            d_mlp_u,
            d_mlp_h,
            d_router_logits,
            d_eids,
            d_ew,
            d_z_in,
            d_z_out,
            d_z_cpu,
            d_y_pairs,
            d_pos_of,
            d_f2,
            d_f3m,
            d_logits,
            d_argmax,
            d_gpu_tok_idx,
            d_gpu_tok_w,
            d_hc_partials,
            d_moe_tasks,
            d_moe_pair_task,
            h_ids,
            h_pos,
            h_phys_dsa,
            h_phys_swa,
            h_block_tables,
            h_swa_rings,
            h_seq_lens,
            h_eng_raw,
            h_eng_valid,
            h_eids,
            h_ew,
            h_z_in,
            h_z_cpu,
            h_pos_of,
            h_gpu_tok_idx,
            h_gpu_tok_w,
            h_moe_tasks,
            h_moe_pair_task,
            h_logits,
            embed_host_table,
            embed_row_bytes,
            h_embed_stage,
            scratch_cpu_eids: vec![-1; max_chunk * HY4_TOPK],
            scratch_pos_of: vec![-1; ATTN_SUBCHUNK * HY4_TOPK],
            scratch_gpu_tok_idx: Vec::with_capacity(max_chunk * HY4_TOPK),
            scratch_gpu_tok_w: Vec::with_capacity(max_chunk * HY4_TOPK),
            scratch_gpu_eids: Vec::with_capacity(128),
            scratch_gpu_counts: [0; HY4_E],
            scratch_gpu_offsets: [0; HY4_E],
            scratch_gpu_cursors: [0; HY4_E],
            scratch_gpu_q_flat: Vec::with_capacity(max_chunk * HY4_TOPK),
            scratch_layer_misses: Vec::with_capacity(max_chunk * HY4_TOPK),
            scratch_pcie_eids: Vec::with_capacity(HY4_TOPK * 4),
            scratch_miss_counts: [0; HY4_E],
            scratch_pcie_scores: Vec::with_capacity(HY4_TOPK * 4),
            scratch_pcie_cands: Vec::with_capacity(HY4_E),
            scratch_row_ids: [0u64; ENGRAM_COLS],
            scratch_cpu_seen: [0u8; HY4_E],
            scratch_cpu_unique_eids: Vec::with_capacity(HY4_E),
            scratch_m1_eids: Vec::with_capacity(128),
            scratch_m2_eids: Vec::with_capacity(64),
            dfly_cand_ids: vec![0; DFLY_TOPN_CANDS],
            dfly_cand_scores: vec![0.0; DFLY_TOPN_CANDS],
            expert_counts: vec![0u64; HY4_MOE_LAYERS * HY4_E],
            record_profile_path: opts.record_profile_path,
            recorded_steps: 0,
            telemetry: Hy4PhaseTelemetry::default(),
            trunk_layer_bytes,
            engram_layer_bytes,
            dfly_weight_bytes,
            dfly,
            dfly_conf_threshold: opts.dfly_conf_threshold,
            arena_pinned,
            pinned_ranges,
            _arena_pins: arena_pins,
            ctx,
        })
    }
}
