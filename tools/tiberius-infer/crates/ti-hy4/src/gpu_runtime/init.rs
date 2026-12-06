use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

use ti_cpu::{ExpertArenaLayout, SkCode, HY4_D, HY4_E, HY4_TOPK};
use ti_cuda::{CublasHandle, CudaBuffer, CudaContext, CudaHostRegistration, CudaStream};
use ti_engram::{ENGRAM_COLS, ENGRAM_ROW_BYTES};
use ti_format::{Hy4Config, WeightFormat};
use ti_kv::{KvDtype, PagedKvPool, KV_BLOCK_SIZE};
use ti_sched::{SuffixDrafter, SUFFIX_RING_CAP};

use crate::attn::AttnPrecision;
use crate::dfly2::{
    dfly_tensor_candidates, resolve_dfly_tensor, DevTensorDesc, DflyAdaptiveController,
    DflyDevState, DflyLayerDevHandles, DraftMode, DFLY_BMAX, DFLY_DEFAULT_MAX_K, DFLY_HIDDEN,
    DFLY_KMAX, DFLY_LOOP_CTRL_BYTES, DFLY_LOOP_OUT_BYTES, DFLY_NUM_LAYERS, DFLY_Q_LORA,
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

use super::prefill::is_soa8_eligible;
use super::ptx::Kernels;
use super::telemetry::Hy4PhaseTelemetry;
use super::{
    compute_hy4_runtime_reserve_bytes, plan_hy4_vram_budget, EngramDevHandles, EngramGpuConsts,
    GpuMoeTask, GpuRuntimeOptions, HcTriple, HeadDevHandles, Hy4GpuRuntime, Hy4ScratchAliasLayout,
    Hy4ScratchPoolId, Hy4VramBudgetInput, IdxLayerHandles, LayerDevHandles, PrefillAttnLayout,
    TrunkDevTensor, VpromSlot, ATTN_SUBCHUNK, HC_PRE_SPLITS, MAX_GPU_MOE_TASKS, MAX_LOGIT_ROWS,
    MAX_PREFILL_CHUNK, VRAM_DEFAULT_PEAK_CAP_BYTES, VRAM_DEFAULT_SPLIT_W_F16,
};

fn sk_code_id_from_u8(c: SkCode) -> Result<i32, String> {
    match c {
        SkCode::S3K => Ok(3),
        SkCode::S4K => Ok(4),
        SkCode::S5K => Ok(5),
        SkCode::S6K => Ok(6),
        SkCode::S8K => Ok(8),
        other => Err(format!("unsupported VRAM expert format {:?}", other)),
    }
}

fn sk_sb_bytes_from_cid(cid: i32) -> Result<usize, String> {
    match cid {
        3 => Ok(102),
        4 => Ok(134),
        5 => Ok(166),
        6 => Ok(198),
        8 => Ok(262),
        other => Err(format!("unsupported S_K code id {other}")),
    }
}

#[allow(clippy::too_many_arguments)]
fn upload_repack_sk_soa8_chunked(
    kernels: &Kernels,
    ctx: &CudaContext,
    dst: &CudaBuffer,
    dst_off: usize,
    scratch: &CudaBuffer,
    src: &[u8],
    format: WeightFormat,
    n: usize,
    k: usize,
    stream: &CudaStream,
) -> Result<(), String> {
    let cid = weight_fmt_to_sk(format)? as i32;
    let sb_bytes = sk_sb_bytes_from_cid(cid)?;
    let row_bytes = (k >> 8) * sb_bytes;
    if src.len() != n * row_bytes || (n & 7) != 0 || (k & 255) != 0 {
        return Err(format!(
            "SoA8 repack mismatch n={n} k={k} bytes={} expected={}",
            src.len(),
            n * row_bytes
        ));
    }
    let min_tile_bytes = 8 * row_bytes;
    let temp_opt = if scratch.bytes() < min_tile_bytes {
        Some(ctx.alloc_bytes(min_tile_bytes)?)
    } else {
        None
    };
    let stage = temp_opt.as_ref().unwrap_or(scratch);
    let max_chunk_rows = ((stage.bytes() / row_bytes) & !7).max(8);
    let mut r0 = 0usize;
    while r0 < n {
        let cn = (n - r0).min(max_chunk_rows);
        let boff = r0 * row_bytes;
        let blen = cn * row_bytes;
        stage.upload_at_async(0, &src[boff..boff + blen], stream)?;
        let (mut ps, mut pd) = (
            stage.as_device_ptr(),
            dst.as_device_ptr() + (dst_off + boff) as u64,
        );
        let (mut n_i, mut k_i, mut cid_i) = (cn as i32, k as i32, cid);
        // SAFETY: stage holds cn x k AoS S_K weights and dst slice holds disjoint cn x k SoA8 output.
        unsafe {
            let mut a: [*mut c_void; 5] = [
                &mut ps as *mut _ as *mut c_void,
                &mut pd as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut cid_i as *mut _ as *mut c_void,
            ];
            kernels.k_repack_sk_soa8_oop.launch(
                ((cn / 8) as u32, (k / 256) as u32, 1),
                (64, 1, 1),
                0,
                stream,
                &mut a,
            )?;
        }
        r0 += cn;
    }
    if temp_opt.is_some() {
        stream.synchronize()?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn upload_repack_kvb_chunked(
    kernels: &Kernels,
    ctx: &CudaContext,
    dst: &CudaBuffer,
    dst_off: usize,
    scratch: &CudaBuffer,
    src: &[u8],
    nh: usize,
    code_id: i32,
    stream: &CudaStream,
) -> Result<(), String> {
    let sb_bytes = sk_sb_bytes_from_cid(code_id)?;
    let head_bytes = 448 * 2 * sb_bytes;
    if src.len() != nh * head_bytes {
        return Err(format!(
            "kv_b repack mismatch nh={nh} bytes={} expected={}",
            src.len(),
            nh * head_bytes
        ));
    }
    let temp_opt = if scratch.bytes() < head_bytes {
        Some(ctx.alloc_bytes(head_bytes)?)
    } else {
        None
    };
    let stage = temp_opt.as_ref().unwrap_or(scratch);
    let max_chunk_nh = (stage.bytes() / head_bytes).max(1);
    let mut h0 = 0usize;
    while h0 < nh {
        let ch = (nh - h0).min(max_chunk_nh);
        let boff = h0 * head_bytes;
        let blen = ch * head_bytes;
        stage.upload_at_async(0, &src[boff..boff + blen], stream)?;
        let (mut ps, mut pd) = (
            stage.as_device_ptr(),
            dst.as_device_ptr() + (dst_off + boff) as u64,
        );
        let (mut nh_i, mut cid_i) = (ch as i32, code_id);
        // SAFETY: stage holds ch heads of AoS kv_b and dst slice holds disjoint ch heads of repacked kv_b.
        unsafe {
            let mut a: [*mut c_void; 4] = [
                &mut ps as *mut _ as *mut c_void,
                &mut pd as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut cid_i as *mut _ as *mut c_void,
            ];
            kernels.k_repack_kvb_oop.launch(
                (ch as u32, 34, 1),
                (256, 1, 1),
                0,
                stream,
                &mut a,
            )?;
        }
        h0 += ch;
    }
    if temp_opt.is_some() {
        stream.synchronize()?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn repack_expert_soa8_inplace(
    kernels: &Kernels,
    base_ptr: u64,
    dev_offset: usize,
    dn_off: usize,
    gu_code: SkCode,
    dn_code: SkCode,
    arena_layout: ExpertArenaLayout,
    stream: &CudaStream,
) -> Result<(), String> {
    let mut w_gu = base_ptr + (dev_offset + 3072) as u64;
    let mut w_dn = base_ptr + (dev_offset + dn_off) as u64;
    let mut d_i = HY4_D as i32;
    let mut gc = sk_code_id_from_u8(gu_code)?;
    let mut dc = sk_code_id_from_u8(dn_code)?;
    if arena_layout == ExpertArenaLayout::InterleavedR4
        && gu_code.supports_r4()
        && dn_code.supports_r4()
    {
        let grid_x = ((((2 * HY4_D) >> 3) + (HY4_D >> 3)) * (HY4_D >> 8)) as u32;
        // SAFETY: R4 expert gate+up (2*HY4_D x HY4_D) and down (HY4_D x HY4_D) weights fit in-place inside dev_offset.
        unsafe {
            let mut a: [*mut c_void; 5] = [
                &mut w_gu as *mut _ as *mut c_void,
                &mut w_dn as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut dc as *mut _ as *mut c_void,
            ];
            return kernels.k_repack_expert_r4_to_soa8_inplace.launch(
                (grid_x, 1, 1),
                (64, 1, 1),
                0,
                stream,
                &mut a,
            );
        }
    }
    let smem = (8
        * (HY4_D >> 8)
        * gu_code.superblock_bytes().max(dn_code.superblock_bytes())) as u32;
    let grid_x = (((2 * HY4_D) >> 3) + (HY4_D >> 3)) as u32;
    // SAFETY: expert gate+up (2*HY4_D x HY4_D) and down (HY4_D x HY4_D) weights fit in-place inside dev_offset.
    unsafe {
        let mut a: [*mut c_void; 5] = [
            &mut w_gu as *mut _ as *mut c_void,
            &mut w_dn as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut gc as *mut _ as *mut c_void,
            &mut dc as *mut _ as *mut c_void,
        ];
        kernels.k_repack_expert_soa8_inplace.launch(
            (grid_x, 1, 1),
            (128, 1, 1),
            smem,
            stream,
            &mut a,
        )
    }
}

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
    if !opts.vcache_frac.is_finite() || !(0.0..=0.98).contains(&opts.vcache_frac) {
        return Err(format!(
            "invalid vcache_frac={} (expected finite in 0.0..=0.98)",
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

fn parse_disable_gpu_indexer_env() -> Result<bool, String> {
    match std::env::var("TI_HY4_DISABLE_GPU_INDEXER") {
        Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "false" | "off" => Ok(false),
            "1" | "true" | "on" => Ok(true),
            other => Err(format!(
                "invalid TI_HY4_DISABLE_GPU_INDEXER='{other}' (expected 0|1|true|false|on|off)"
            )),
        },
        Err(_) => Ok(false),
    }
}

fn parse_idx_kpool_fp16_env() -> Result<bool, String> {
    match std::env::var("TI_HY4_IDX_KPOOL_FP16") {
        Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "false" | "off" => Ok(false),
            "1" | "true" | "on" => Ok(true),
            other => Err(format!(
                "invalid TI_HY4_IDX_KPOOL_FP16='{other}' (expected 0|1|true|false|on|off)"
            )),
        },
        Err(_) => Ok(false),
    }
}

fn should_enable_gpu_indexer(weights: &Hy4Weights, cfg: &Hy4Config) -> Result<bool, String> {
    if parse_disable_gpu_indexer_env()? {
        return Ok(false);
    }
    if cfg.kpool != 4
        || (KV_BLOCK_SIZE % cfg.kpool) != 0
        || cfg.n_idx_head != 16
        || cfg.idx_dim != 128
        || cfg.heads_sparse < 4
        || cfg.index_topk <= cfg.kpool
        || (cfg.index_topk % cfg.kpool) != 0
    {
        return Ok(false);
    }
    let mut n_dsa = 0usize;
    for (il, &is_swa) in cfg.is_swa.iter().enumerate().take(cfg.n_layers) {
        if is_swa {
            continue;
        }
        n_dsa += 1;
        let pi = format!("model.layers.{il}.self_attn.compressed_indexer");
        let required_names = [
            format!("{pi}.query_projection.weight"),
            format!("{pi}.token_key_projection.weight"),
            format!("{pi}.head_weight_projection.weight"),
            format!("{pi}.key_value_projection.weight"),
            format!("{pi}.key_gate_projection.weight"),
            format!("{pi}.intra_group_ape"),
            format!("{pi}.key_norm.weight"),
            format!("{pi}.token_key_norm.weight"),
        ];
        for name in &required_names {
            let Some(tt) = weights.manifest.trunk_tensors.get(name) else {
                return Ok(false);
            };
            if name.ends_with(".key_value_projection.weight")
                || name.ends_with(".key_gate_projection.weight")
            {
                if tt.format != WeightFormat::Q8Row {
                    return Ok(false);
                }
            } else if (name.ends_with(".intra_group_ape")
                || name.ends_with(".key_norm.weight")
                || name.ends_with(".token_key_norm.weight"))
                && tt.format != WeightFormat::F32
            {
                return Ok(false);
            }
        }
    }
    Ok(n_dsa > 0)
}

fn required_gpu_trunk_tensors(
    weights: &Hy4Weights,
    cfg: &Hy4Config,
    has_engram: bool,
    host_staged_embed: bool,
    enable_gpu_indexer: bool,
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
        if enable_gpu_indexer && !cfg.is_swa[il] {
            let pi = format!("{pa}.compressed_indexer");
            req.insert(format!("{pi}.query_projection.weight"));
            req.insert(format!("{pi}.token_key_projection.weight"));
            req.insert(format!("{pi}.head_weight_projection.weight"));
            req.insert(format!("{pi}.key_value_projection.weight"));
            req.insert(format!("{pi}.key_gate_projection.weight"));
            req.insert(format!("{pi}.intra_group_ape"));
            req.insert(format!("{pi}.key_norm.weight"));
            req.insert(format!("{pi}.token_key_norm.weight"));
        }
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

#[allow(clippy::too_many_arguments)]
fn upload_trunk_tensors(
    weights: &Hy4Weights,
    required: &BTreeSet<String>,
    kernels: &Kernels,
    repack_kvb: bool,
    max_nh: usize,
    split_w_f16: bool,
    ctx: &CudaContext,
    stream: &CudaStream,
) -> Result<(CudaBuffer, BTreeMap<String, TrunkDevTensor>, usize, CudaBuffer), String> {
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

    let align256 = |n: usize| (n + 255) & !255;
    let full_w_f16_bytes = max_w_f16_elems * 2;
    let w_f16_bytes = if split_w_f16 {
        let kv_b_bytes = align256(max_nh * 448 * 512 * 2);
        let q_b_w_bytes = align256(max_nh * 256 * DFLY_Q_LORA * 2);
        let half_max = align256((max_w_f16_elems / 2) * 2);
        kv_b_bytes
            .saturating_add(q_b_w_bytes)
            .max(half_max)
            .min(full_w_f16_bytes)
    } else {
        full_w_f16_bytes
    };
    let d_w_f16 = ctx.alloc_bytes(w_f16_bytes)?;
    let d_trunk = ctx.alloc_bytes(trunk_cursor)?;
    let trunk_base = d_trunk.as_device_ptr();
    for name in &names {
        let (_, src) = weights.trunk_tensor(name)?;
        let (off, bytes, format, n, k) = trunk_offsets[name];
        if repack_kvb
            && name.ends_with(".kv_b_proj.weight")
            && k == 512
            && (n % 448) == 0
            && is_soa8_eligible(format, n, k)
        {
            let cid = weight_fmt_to_sk(format)? as i32;
            upload_repack_kvb_chunked(
                kernels,
                ctx,
                &d_trunk,
                off,
                &d_w_f16,
                src,
                n / 448,
                cid,
                stream,
            )?;
        } else if name != "model.embed_tokens.weight"
            && !name.ends_with(".kv_b_proj.weight")
            && is_soa8_eligible(format, n, k)
        {
            upload_repack_sk_soa8_chunked(
                kernels,
                ctx,
                &d_trunk,
                off,
                &d_w_f16,
                src,
                format,
                n,
                k,
                stream,
            )?;
        } else {
            d_trunk.upload_at_async(off, src, stream)?;
        }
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
    Ok((d_trunk, trunk_map, max_w_f16_elems, d_w_f16))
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

#[allow(clippy::too_many_arguments)]
fn build_layer_handles(
    cfg: &Hy4Config,
    trunk_map: &BTreeMap<String, TrunkDevTensor>,
    dsa_kv_base_ptr: u64,
    d_swa_kv: &CudaBuffer,
    dsa_layer_stride: usize,
    swa_layer_stride: usize,
    d_idx_kpool: &CudaBuffer,
    d_idx_ivg_tail: &CudaBuffer,
    idx_kpool_layer_stride: usize,
    idx_tail_layer_stride: usize,
    enable_gpu_indexer: bool,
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
            dsa_kv_base_ptr + (dsa_i * dsa_layer_stride) as u64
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
        let idx = if enable_gpu_indexer && !is_swa {
            let dsa_i = dsa_layer_idx[il]
                .ok_or_else(|| format!("missing DSA layer index for layer {il}"))?;
            let pi = format!("{pa}.compressed_indexer");
            Some(IdxLayerHandles {
                q_proj: req_t(&format!("{pi}.query_projection.weight"))?,
                tk_proj: req_t(&format!("{pi}.token_key_projection.weight"))?,
                hw_proj: req_t(&format!("{pi}.head_weight_projection.weight"))?,
                kv_proj_ptr: req_t(&format!("{pi}.key_value_projection.weight"))?.dev_ptr,
                kg_proj_ptr: req_t(&format!("{pi}.key_gate_projection.weight"))?.dev_ptr,
                ape_ptr: req_t(&format!("{pi}.intra_group_ape"))?.dev_ptr,
                knw_ptr: req_t(&format!("{pi}.key_norm.weight"))?.dev_ptr,
                tknw_ptr: req_t(&format!("{pi}.token_key_norm.weight"))?.dev_ptr,
                kpool_ptr: d_idx_kpool.as_device_ptr() + (dsa_i * idx_kpool_layer_stride) as u64,
                ivg_tail_ptr: d_idx_ivg_tail.as_device_ptr() + (dsa_i * idx_tail_layer_stride) as u64,
            })
        } else {
            None
        };
        if let Some(ref ih) = idx {
            l_bytes = l_bytes.saturating_add(ih.tk_proj.bytes as u64);
        }
        trunk_layer_bytes.push(l_bytes);

        layers.push(LayerDevHandles {
            is_swa,
            nh,
            theta,
            kv_cache_ptr,
            idx,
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

#[allow(clippy::too_many_arguments)]
fn init_dfly_state(
    weights: &Hy4Weights,
    kernels: &Kernels,
    repack_scratch: &CudaBuffer,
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
        if name.ends_with(".kv_b_proj.weight")
            && k == 512
            && (n % 448) == 0
            && is_soa8_eligible(format, n, k)
        {
            let cid = weight_fmt_to_sk(format)? as i32;
            upload_repack_kvb_chunked(
                kernels,
                ctx,
                &d_dfly_weights,
                off,
                repack_scratch,
                src,
                n / 448,
                cid,
                stream,
            )?;
        } else if !name.ends_with(".kv_b_proj.weight") && is_soa8_eligible(format, n, k) {
            upload_repack_sk_soa8_chunked(
                kernels,
                ctx,
                &d_dfly_weights,
                off,
                repack_scratch,
                src,
                format,
                n,
                k,
                stream,
            )?;
        } else {
            d_dfly_weights.upload_at_async(off, src, stream)?;
        }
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

    let max_batch_reqs = (DFLY_BMAX / 2).max(1);
    let d_h = ctx.alloc_bytes(DFLY_BMAX * DFLY_HIDDEN * 4)?;
    let d_hf = ctx.alloc_bytes(DFLY_BMAX * DFLY_HIDDEN * 4)?;
    let d_hcin = ctx.alloc_bytes(max_batch_reqs * 2 * DFLY_HIDDEN * 4)?;
    let d_ec = ctx.alloc_bytes(DFLY_HIDDEN * 4)?;
    let d_hcorr = ctx.alloc_bytes(max_batch_reqs * DFLY_HIDDEN * 4)?;
    let d_draft_kv = ctx.alloc_bytes(DFLY_NUM_LAYERS * DFLY_BMAX * sb)?;
    let d_draft_slots = ctx.alloc_bytes(DFLY_BMAX * 4)?;
    let slot_init: [i32; DFLY_BMAX] = [0, 1, 2, 3, 4, 5, 6, 7];
    d_draft_slots.upload_async(&slot_init, stream)?;
    let d_conf = ctx.alloc_bytes(max_batch_reqs * 4)?;
    let d_h_slots = ctx.alloc_bytes(max_swa_rings * DFLY_HIDDEN * 4)?;
    let d_swa_backup = ctx.alloc_bytes(n_swa_layers.max(1) * DFLY_KMAX * sb)?;
    let d_swa_snap_slots = ctx.alloc_bytes(DFLY_KMAX * 4)?;
    let d_cand = ctx.alloc_bytes(DFLY_KMAX * DFLY_TOPN_CANDS * 4)?;
    let d_cscore = ctx.alloc_bytes(max_batch_reqs.max(1) * DFLY_TOPN_CANDS * 4)?;
    let h_cand = ctx.alloc_pinned_bytes(DFLY_KMAX * DFLY_TOPN_CANDS * 4)?;
    let h_cscore = ctx.alloc_pinned_bytes(max_batch_reqs.max(1) * DFLY_TOPN_CANDS * 4)?;
    let h_conf = ctx.alloc_pinned_bytes(max_batch_reqs * 4)?;
    let d_loop_ctrl = ctx.alloc_bytes(DFLY_LOOP_CTRL_BYTES.max(64))?;
    let h_loop_ctrl = ctx.alloc_pinned_bytes(DFLY_LOOP_CTRL_BYTES.max(64))?;
    let d_loop_out = ctx.alloc_bytes(DFLY_LOOP_OUT_BYTES.max(64))?;
    let h_loop_out = ctx.alloc_pinned_bytes(DFLY_LOOP_OUT_BYTES.max(64))?;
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
        + d_cscore.bytes()
        + d_loop_ctrl.bytes()
        + d_loop_out.bytes();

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
        d_loop_ctrl,
        h_loop_ctrl,
        d_loop_out,
        h_loop_out,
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
        let (_embed_host_map, embed_host_uva_ptr) = if let Some(ref table) = embed_host_table {
            if ctx.can_map_host_memory().unwrap_or(false) {
                match ctx.register_host_memory_devicemap(
                    table.as_ptr() as *mut u8,
                    table.len(),
                    true,
                ) {
                    Ok(mapped) => {
                        let ptr = mapped.as_device_ptr();
                        (Some(mapped), ptr)
                    }
                    Err(e) => {
                        eprintln!("[ti-hy4] UVA embed mapping unavailable (staged fallback): {e}");
                        (None, 0u64)
                    }
                }
            } else {
                (None, 0u64)
            }
        } else {
            (None, 0u64)
        };
        let arena_layout = weights.arena.layout();
        let gpu_indexer_enabled = should_enable_gpu_indexer(&weights, &cfg)?;
        let max_nh = cfg.heads_swa.max(cfg.heads_sparse);
        let required_trunk = required_gpu_trunk_tensors(
            &weights,
            &cfg,
            engram.is_some(),
            host_staged_embed,
            gpu_indexer_enabled,
        );
        let (d_trunk, trunk_map, max_w_f16_elems, d_w_f16) = upload_trunk_tensors(
            &weights,
            &required_trunk,
            &kernels,
            has_cublas,
            max_nh,
            VRAM_DEFAULT_SPLIT_W_F16,
            &ctx,
            &stream,
        )?;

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
        let dsa_kv_alloc_bytes = (kv_pool.n_dsa_layers * dsa_layer_stride).max(64);
        let (d_dsa_kv, d_dsa_kv_host, dsa_kv_base_ptr, dsa_kv_vram_bytes, dsa_kv_host_bytes, dsa_kv_host_numa_bound) =
            if opts.dsa_kv_host {
                let mapped = ctx.alloc_host_mapped_numa_preferred(dsa_kv_alloc_bytes, Some(1))?;
                let dptr = mapped.as_device_ptr();
                let nb = mapped.numa_bound();
                let hbytes = mapped.bytes();
                eprintln!(
                    "[ti-hy4] d_dsa_kv host-UVA mapped {:.2} MiB (numa_node1={nb})",
                    hbytes as f64 / (1024.0 * 1024.0)
                );
                (None, Some(mapped), dptr, 0usize, hbytes, nb)
            } else {
                let buf = ctx.alloc_bytes(dsa_kv_alloc_bytes)?;
                let dptr = buf.as_device_ptr();
                let vbytes = buf.bytes();
                (Some(buf), None, dptr, vbytes, 0usize, false)
            };
        let d_swa_kv = ctx.alloc_bytes((kv_pool.n_swa_layers * swa_layer_stride).max(64))?;
        let idx_kpool_q8 = gpu_indexer_enabled && !parse_idx_kpool_fp16_env()?;
        let idx_max_g = if gpu_indexer_enabled {
            max_dsa_blocks * (KV_BLOCK_SIZE / cfg.kpool)
        } else {
            0usize
        };
        let idx_kpool_grp_bytes = if idx_kpool_q8 { 136usize } else { cfg.idx_dim * 2 };
        let idx_kpool_layer_stride = idx_max_g * idx_kpool_grp_bytes;
        let idx_tail_layer_stride = max_swa_rings * 16 * (2 * cfg.idx_dim) * 4;
        let d_idx_kpool = ctx.alloc_bytes(if gpu_indexer_enabled {
            (kv_pool.n_dsa_layers * idx_kpool_layer_stride).max(64)
        } else {
            64
        })?;
        let d_idx_ivg_tail = ctx.alloc_bytes(if gpu_indexer_enabled {
            (kv_pool.n_dsa_layers * idx_tail_layer_stride).max(64)
        } else {
            64
        })?;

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
            dsa_kv_base_ptr,
            &d_swa_kv,
            dsa_layer_stride,
            swa_layer_stride,
            &d_idx_kpool,
            &d_idx_ivg_tail,
            idx_kpool_layer_stride,
            idx_tail_layer_stride,
            gpu_indexer_enabled,
            host_staged_embed,
        )?;

        let moe_layers = cfg.n_layers - 1;
        let mut max_expert_body = 0usize;
        for ml in 0..moe_layers {
            for eid in 0..HY4_E {
                if let Some((meta, _)) = weights.arena.expert(ml, eid) {
                    max_expert_body = max_expert_body.max(meta.body_bytes);
                }
            }
        }
        let pcie_slot_bytes = ((max_expert_body.max(4096) + 4095) & !4095).min(12usize << 20);

        let max_k = 16_384usize;
        let max_chunk = opts.prefill_chunk.clamp(ATTN_SUBCHUNK, MAX_PREFILL_CHUNK);
        let inter0 = layers
            .first()
            .and_then(|l| l.dense_gate)
            .ok_or_else(|| "missing layer 0 dense_gate tensor".to_string())?
            .n;
        let prefill_layout = PrefillAttnLayout::new(max_nh);
        let idx_n_top = if gpu_indexer_enabled {
            cfg.index_topk / cfg.kpool - 1
        } else {
            0usize
        };
        let mut alias_layout = Hy4ScratchAliasLayout::new(
            max_chunk,
            cfg.hidden,
            max_nh,
            inter0,
            cfg.vocab,
            max_w_f16_elems,
            pcie_slot_bytes,
            VRAM_DEFAULT_SPLIT_W_F16,
        );
        if gpu_indexer_enabled {
            alias_layout = alias_layout.with_indexer_scratch(max_chunk, idx_n_top, idx_max_g);
        }
        alias_layout.verify_disjoint_lifetimes()?;
        assert_eq!(d_w_f16.bytes(), alias_layout.w_f16_bytes);
        let x_f16_elems = (ATTN_SUBCHUNK * max_k).max(max_chunk * HY4_D);

        let d_x_f16 = ctx.alloc_bytes(x_f16_elems * 2)?;

        let d_ids = ctx.alloc_bytes(max_chunk * 4)?;
        let d_pos = ctx.alloc_bytes(max_chunk * 4)?;
        let d_phys_dsa = ctx.alloc_bytes(max_chunk * 4)?;
        let d_phys_swa = ctx.alloc_bytes(max_chunk * 4)?;
        let bt_cap_rows = max_swa_rings.max(MAX_LOGIT_ROWS);
        let d_block_tables = ctx.alloc_bytes(bt_cap_rows * max_dsa_blocks.max(1) * 4)?;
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
        let d_q_b = ctx.alloc_bytes(alias_layout.q_b_bytes)?;
        let d_gate = ctx.alloc_bytes(ATTN_SUBCHUNK * max_nh * 256 * 4)?;
        let d_kv_a = ctx.alloc_bytes(alias_layout.kv_a_hoist_bytes)?;
        let d_kv_b_f32 = ctx.alloc_bytes(if has_cublas {
            alias_layout.kv_b_f32_bytes
        } else {
            (max_nh * 448 * 512 * 4).max(alias_layout.kv_b_f32_bytes)
        })?;
        let d_qa = ctx.alloc_bytes(alias_layout.qa_bytes)?;
        let d_ctx = ctx.alloc_bytes(alias_layout.ctx_bytes)?;
        let d_o_proj = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.hidden * 4)?;

        let q8_elems = (8 * max_k).max(ATTN_SUBCHUNK * HY4_D);
        let d_q12 = ctx.alloc_bytes(q8_elems * 2)?;
        let d_ds4 = ctx.alloc_bytes((q8_elems / 64) * 16)?;

        let d_eng_raw = ctx.alloc_bytes(ATTN_SUBCHUNK * ENGRAM_COLS * ENGRAM_ROW_BYTES)?;
        let d_eng_valid = ctx.alloc_bytes(ATTN_SUBCHUNK * ENGRAM_COLS)?;
        let d_eng_er = ctx.alloc_bytes(ATTN_SUBCHUNK * 1536 * 4)?;

        let alloc_aliased = |sl: super::ScratchSlice| -> Result<CudaBuffer, String> {
            if sl.pool == Hy4ScratchPoolId::Dedicated {
                ctx.alloc_bytes(sl.bytes)
            } else {
                ctx.alloc_bytes(64)
            }
        };
        let d_mlp_g = alloc_aliased(alias_layout.mlp_g)?;
        let d_mlp_u = alloc_aliased(alias_layout.mlp_u)?;
        let d_mlp_h = alloc_aliased(alias_layout.mlp_h)?;
        let d_router_logits = alloc_aliased(alias_layout.router_logits)?;
        let d_eids = ctx.alloc_bytes(max_chunk * HY4_TOPK * 4)?;
        let d_ew = ctx.alloc_bytes(max_chunk * HY4_TOPK * 4)?;
        let d_z_in = ctx.alloc_bytes(max_chunk * HY4_D * 4)?;
        let d_z_out = ctx.alloc_bytes(max_chunk * HY4_D * 4)?;
        let d_z_cpu = ctx.alloc_bytes(max_chunk * HY4_D * 4)?;
        let d_y_pairs = ctx.alloc_bytes(alias_layout.y_pairs_bytes)?;
        let d_pos_of = ctx.alloc_bytes(ATTN_SUBCHUNK * HY4_TOPK * 4)?;
        let d_f2 = alloc_aliased(alias_layout.f2)?;
        let d_f3m = ctx.alloc_bytes(max_chunk * cfg.hidden * 4)?;
        let d_logits = alloc_aliased(alias_layout.logits)?;
        let d_logits_sum_exp = ctx.alloc_bytes((MAX_LOGIT_ROWS * 4).max(64))?;
        let d_argmax = ctx.alloc_bytes(MAX_LOGIT_ROWS * 4)?;
        assert_eq!(std::mem::size_of::<GpuMoeTask>(), 48);
        let d_gpu_tok_idx = ctx.alloc_bytes(max_chunk * HY4_TOPK * 4)?;
        let d_gpu_tok_w = ctx.alloc_bytes(max_chunk * HY4_TOPK * 4)?;
        let d_hc_partials = ctx.alloc_bytes(MAX_LOGIT_ROWS * HC_PRE_SPLITS * 9 * 4)?;
        let d_moe_tasks = ctx.alloc_bytes(MAX_GPU_MOE_TASKS * std::mem::size_of::<GpuMoeTask>())?;
        let d_moe_pair_task = ctx.alloc_bytes(ATTN_SUBCHUNK * 4)?;
        let idx_n_blks = (max_chunk + 31) / 32;
        let d_idx_top_g = if gpu_indexer_enabled {
            alloc_aliased(alias_layout.idx_top_g)?
        } else {
            ctx.alloc_bytes(64)?
        };
        let d_idx_u_groups = if gpu_indexer_enabled {
            alloc_aliased(alias_layout.idx_u_groups)?
        } else {
            ctx.alloc_bytes(64)?
        };
        let d_idx_u_masks = if gpu_indexer_enabled {
            alloc_aliased(alias_layout.idx_u_masks)?
        } else {
            ctx.alloc_bytes(64)?
        };
        let d_idx_u_counts = ctx.alloc_bytes((idx_n_blks * 4).max(64))?;
        let h_idx_u_counts = ctx.alloc_pinned_bytes((idx_n_blks * 4).max(64))?;
        let topk_part_bytes = if gpu_indexer_enabled && idx_max_g > 16_384 {
            (512usize * idx_n_top.max(1) * 4).max(64)
        } else {
            64
        };
        let d_idx_topk_part_scores = ctx.alloc_bytes(topk_part_bytes)?;
        let d_idx_topk_part_idx = ctx.alloc_bytes(topk_part_bytes)?;
        let dfly_top_g_stride = idx_n_top.max(1);
        let dfly_top_g_enabled = gpu_indexer_enabled && opts.draft_mode == DraftMode::Dfly2;
        let d_dfly_top_g = ctx.alloc_bytes(if dfly_top_g_enabled {
            (max_swa_rings * DFLY_NUM_LAYERS * dfly_top_g_stride * 4).max(64)
        } else {
            64
        })?;
        let d_dfly_top_g_step = ctx.alloc_bytes(if dfly_top_g_enabled {
            (MAX_LOGIT_ROWS * DFLY_NUM_LAYERS * dfly_top_g_stride * 4).max(64)
        } else {
            64
        })?;
        let d_dfly_active_top_g = ctx.alloc_bytes(if dfly_top_g_enabled {
            (4 * DFLY_NUM_LAYERS * dfly_top_g_stride * 4).max(64)
        } else {
            64
        })?;
        let d_dfly_active_top_g_pos = ctx.alloc_bytes(64)?;
        let h_dfly_active_top_g_pos = ctx.alloc_pinned_bytes(64)?;
        {
            // SAFETY: h_dfly_active_top_g_pos holds 64 bytes (16 i32s); init slots 0..8 to -1.
            let pos_init = unsafe {
                core::slice::from_raw_parts_mut(
                    h_dfly_active_top_g_pos.as_ptr() as *mut i32,
                    8,
                )
            };
            pos_init.fill(-1);
            d_dfly_active_top_g_pos.upload_async(&pos_init[..4], &stream)?;
        }

        let h_ids = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_pos = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_phys_dsa = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_phys_swa = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_block_tables = ctx.alloc_pinned_bytes(bt_cap_rows * max_dsa_blocks.max(1) * 4)?;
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

        let engram_consts_bytes: usize = engram_handles
            .iter()
            .filter_map(|opt| opt.as_ref())
            .map(|eh| {
                eh.consts.d_lnw.bytes()
                    + eh.consts.d_kvb.bytes()
                    + eh.consts.d_egate.bytes()
                    + eh.consts.d_pre_gamma.bytes()
                    + eh.consts.d_hcs.bytes()
            })
            .sum();

        let scratch_bytes = d_w_f16.bytes()
            + d_x_f16.bytes()
            + d_ids.bytes()
            + d_pos.bytes()
            + d_phys_dsa.bytes()
            + d_phys_swa.bytes()
            + d_block_tables.bytes()
            + d_swa_rings.bytes()
            + d_seq_lens.bytes()
            + d_swa_stage.bytes()
            + d_swa_stage_slots.bytes()
            + d_x.bytes()
            + d_x_logits.bytes()
            + d_cur.bytes()
            + d_post.bytes()
            + d_q_a.bytes()
            + d_qr.bytes()
            + d_q_b.bytes()
            + d_gate.bytes()
            + d_kv_a.bytes()
            + d_kv_b_f32.bytes()
            + d_qa.bytes()
            + d_ctx.bytes()
            + d_o_proj.bytes()
            + d_q12.bytes()
            + d_ds4.bytes()
            + d_eng_raw.bytes()
            + d_eng_valid.bytes()
            + d_eng_er.bytes()
            + d_mlp_g.bytes()
            + d_mlp_u.bytes()
            + d_mlp_h.bytes()
            + d_router_logits.bytes()
            + d_eids.bytes()
            + d_ew.bytes()
            + d_z_in.bytes()
            + d_z_out.bytes()
            + d_z_cpu.bytes()
            + d_y_pairs.bytes()
            + d_pos_of.bytes()
            + d_f2.bytes()
            + d_f3m.bytes()
            + d_logits.bytes()
            + d_logits_sum_exp.bytes()
            + d_argmax.bytes()
            + d_gpu_tok_idx.bytes()
            + d_gpu_tok_w.bytes()
            + d_hc_partials.bytes()
            + d_moe_tasks.bytes()
            + d_moe_pair_task.bytes()
            + d_idx_top_g.bytes()
            + d_idx_u_groups.bytes()
            + d_idx_u_masks.bytes()
            + d_idx_u_counts.bytes()
            + {
                const CUDA_SLAB_BYTES: usize = 2 * 1024 * 1024;
                let slab_round =
                    |n: usize| (n.max(1) + CUDA_SLAB_BYTES - 1) & !(CUDA_SLAB_BYTES - 1);
                slab_round(d_idx_topk_part_scores.bytes())
                    + slab_round(d_idx_topk_part_idx.bytes())
                    + slab_round(d_dfly_top_g.bytes())
                    + slab_round(d_dfly_top_g_step.bytes())
                    + slab_round(d_dfly_active_top_g.bytes())
                    + slab_round(d_dfly_active_top_g_pos.bytes())
                    + 6 * 1024 * 1024
            };

        let dfly = if opts.draft_mode == DraftMode::Dfly2 {
            Some(init_dfly_state(
                &weights,
                &kernels,
                &d_w_f16,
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

        let mut vram_experts: Vec<Option<GpuExpertEntry>> = Vec::with_capacity(moe_layers * HY4_E);
        for _ in 0..(moe_layers * HY4_E) {
            vram_experts.push(None);
        }
        let d_pcie_scratch = [
            alloc_aliased(alias_layout.pcie_scratch_0)?,
            alloc_aliased(alias_layout.pcie_scratch_1)?,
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
        let pinned_arena_bytes: usize = pinned_ranges
            .iter()
            .map(|&(s, e)| e.saturating_sub(s))
            .sum();

        let vram_plan = plan_hy4_vram_budget(&Hy4VramBudgetInput {
            trunk_bytes: d_trunk.bytes() + engram_consts_bytes,
            dsa_kv_bytes: dsa_kv_vram_bytes + d_idx_kpool.bytes() + d_idx_ivg_tail.bytes(),
            swa_kv_bytes: d_swa_kv.bytes(),
            scratch_bytes,
            dfly_bytes: dfly_vram_bytes,
            pcie_scratch_bytes: pcie_vram_bytes,
            cuda_runtime_reserve_bytes: compute_hy4_runtime_reserve_bytes(
                dfly.is_some(),
                pinned_arena_bytes.saturating_add(dsa_kv_host_bytes),
            ),
            requested_experts_mib: opts.vram_experts_mib,
            peak_cap_bytes: VRAM_DEFAULT_PEAK_CAP_BYTES,
        })?;
        let base_vram = vram_plan.base_bytes;

        let mut d_vram_experts: Option<CudaBuffer> = None;
        let mut vram_experts_loaded = 0usize;
        let mut expert_vram_bytes = 0usize;
        let mut vcache = AdaptiveVcache::new(moe_layers, 0, 0, 0);
        vcache.decay = opts.vcache_decay.clamp(0.5, 0.99999);
        let mut vprom_ring: Vec<VpromSlot> = Vec::new();

        if opts.vram_experts_mib > 0 {
            let budget = vram_plan.expert_budget_bytes;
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

                let vcache_frac = opts.vcache_frac.clamp(0.0, 0.98);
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
                    let buf_base = buf.as_device_ptr();
                    for (ml, eid, aligned, dn_off, gu_code, dn_code) in selected {
                        if let Some((_, body)) = weights.arena.expert(ml, eid) {
                            buf.upload_at_async(aligned, body, &stream)?;
                            repack_expert_soa8_inplace(
                                &kernels,
                                buf_base,
                                aligned,
                                dn_off,
                                gu_code,
                                dn_code,
                                arena_layout,
                                &stream,
                            )?;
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
                    vcache.enable_wave9_policy();
                    for (slot, (ml, eid, dev_off, _cap, dn_off, gu_code, dn_code)) in
                        vcache_plan.into_iter().enumerate()
                    {
                        if let Some((_, body)) = weights.arena.expert(ml, eid) {
                            buf.upload_at_async(dev_off, body, &stream)?;
                            repack_expert_soa8_inplace(
                                &kernels,
                                buf_base,
                                dev_off,
                                dn_off,
                                gu_code,
                                dn_code,
                                arena_layout,
                                &stream,
                            )?;
                            vram_experts[ml * HY4_E + eid] = Some(GpuExpertEntry {
                                dev_offset: dev_off,
                                dn_off,
                                gu_code,
                                dn_code,
                                vcache_slot: slot as i32,
                            });
                            vcache.slots[slot] = VcacheSlotState::Ready { ml, eid };
                            vcache.set_slot_body_bytes(slot, body.len());
                            if profile_counts.is_none() {
                                vcache.seed_expert(ml, eid, 0.5, 1);
                            }
                            vram_experts_loaded += 1;
                        }
                    }
                    if let Some(ref counts) = profile_counts {
                        vcache.seed_profile_global(counts, &vram_experts, 1);
                    } else {
                        vcache.sync_free_slots();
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
                    expert_vram_bytes = total_buf_bytes;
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
        let dfly_expand_k = opts.dfly_max_k.clamp(1, DFLY_KMAX);
        let dfly_base_k = dfly_expand_k.min(DFLY_DEFAULT_MAX_K);
        let dfly_ctrl = dfly.as_ref().map(|_| {
            DflyAdaptiveController::new(
                dfly_base_k,
                dfly_expand_k,
                opts.dfly_conf_threshold,
                deterministic,
            )
        });
        let batched_suffix = if dfly.is_some() {
            (0..max_swa_rings)
                .map(|_| SuffixDrafter::new(SUFFIX_RING_CAP))
                .collect()
        } else {
            Vec::new()
        };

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
            arena_layout,
            dfly_max_k: dfly_expand_k,
            dsa_kv_host: opts.dsa_kv_host,
            dsa_kv_host_numa_bound,
            total_vram_bytes,
            vram_experts_loaded,
            last_profile: StepProfile::default(),
            total_profile: StepProfile::default(),
            decode_graphs: BTreeMap::new(),
            dfly_graphs: BTreeMap::new(),
            dfly_topn_graphs: BTreeMap::new(),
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
            _d_dsa_kv_host: d_dsa_kv_host,
            d_swa_kv,
            swa_layer_stride,
            swa_slot_bytes: sb,
            d_swa_stage,
            d_swa_stage_slots,
            gpu_indexer_enabled,
            idx_kpool_q8,
            idx_max_g,
            idx_u_stride: alias_layout.idx_u_stride.max(1),
            _d_idx_kpool: d_idx_kpool,
            _d_idx_ivg_tail: d_idx_ivg_tail,
            d_idx_top_g,
            d_idx_u_groups,
            d_idx_u_masks,
            d_idx_u_counts,
            h_idx_u_counts,
            d_idx_topk_part_scores,
            d_idx_topk_part_idx,
            bt_cap_rows,
            bt_shadow: vec![Vec::new(); bt_cap_rows],
            d_dfly_top_g,
            d_dfly_top_g_step,
            d_dfly_active_top_g,
            d_dfly_active_top_g_pos,
            h_dfly_active_top_g_pos,
            dfly_top_g_pos: vec![-1; max_swa_rings],
            dfly_top_g_stride,
            last_step_had_dfly_top_g: false,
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
            alias_layout,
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
            d_logits_sum_exp,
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
            _embed_host_map,
            embed_host_uva_ptr,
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
            dfly_ctrl,
            batched_suffix,
            dfly_last_confs: [0.0; DFLY_KMAX],
            dfly_last_n_confs: 0,
            dfly_last_used_suffix: false,
            dfly_last_draft_ms: 0.0,
            last_spec_was_batched: false,
            swa_snap_active: false,
            swa_snap_n_slots: 0,
            batched_spec_base_c: 0,
            batched_spec_acc_mask: 0,
            batched_slot_meta: [(false, 0, 0.0); 4],
            batched_dfly_drafted_count: 0,
            batched_dfly_accepted_count: 0,
            batched_dfly_zero_streak: 0,
            batched_dfly_cooldown: 0,
            last_step_m: 1,
            last_step_ms: 0.0,
            arena_pinned,
            pinned_ranges,
            _arena_pins: arena_pins,
            ctx,
        })
    }
}
