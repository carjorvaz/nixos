use std::path::Path;

use ti_cuda::{CublasHandle, CudaBuffer, CudaContext, CudaStream};
use ti_format::gguf::{GgmlType, GgufModel};

use crate::config::{
    plan_qwen4_vram_budget, GdnBetaAlphaLayout, GdnQkvGateLayout, HcDownInjectLayout,
    Qwen4BudgetInput, Qwen4Config, Qwen4LayerTensors, Qwen4MixerTensors, Qwen4RuntimeConfig,
    Qwen4TensorMap, Qwen4TensorSpec, DEFAULT_CUDA_CONTEXT_OVERHEAD_MIB,
};
use crate::cpu_iq::Qwen4CpuPool;
use crate::moe::CpuMoeDispatch;
use crate::mtp::Qwen4MtpHeadDev;
use crate::ple::{PleHashConfig, PleTable};
use crate::ptx::load_or_compile_qwen4_ptx;
use crate::quants::{bf16_to_f32, f16_to_f32, f32_to_f16};
use crate::runtime::cuda_graphs::DecodeGraphs;
use crate::runtime::dflash2_gpu::Dflash2GpuState;
use crate::runtime::telemetry::Qwen4Stats;
use crate::runtime::{
    DevWeight, DoorbellDev, GdnBetaAlphaDev, GdnLayerDev, GdnQkvGateDev, GridTablesDev,
    HcDownInjectDev, Kernels, L2PrefetchTable, MixerLayerDev, PleLayerDev, QsaLayerDev,
    Qwen4LayerDev, Qwen4Runtime, Qwen4Scratch, SlotPtrTablesDev, DFLASH2_TAP_LAYERS,
};
use crate::state::{
    GdnCheckpointPool, MtpSpecShadow, Qwen4SlotState, DEFAULT_CHECKPOINT_POOL_BYTES,
    QSA_VMM_INIT_TOKENS,
};
use crate::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
};
use crate::vcache::{DaxDirectWindow, LayerExpertLayout, Qwen4Vcache};

fn tensor_slice<'a>(gguf: &'a GgufModel, name: &str) -> Result<&'a [u8], String> {
    gguf.tensor_bytes(name)
        .ok_or_else(|| format!("missing tensor bytes for {name}"))
}

fn decode_to_f32_vec(ty: GgmlType, bytes: &[u8]) -> Result<Vec<f32>, String> {
    match ty {
        GgmlType::F32 => {
            if bytes.len() % 4 != 0 {
                return Err(format!("F32 tensor len {} not multiple of 4", bytes.len()));
            }
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for c in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(out)
        }
        GgmlType::F16 => {
            if bytes.len() % 2 != 0 {
                return Err(format!("F16 tensor len {} not multiple of 2", bytes.len()));
            }
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for c in bytes.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(out)
        }
        GgmlType::BF16 => {
            if bytes.len() % 2 != 0 {
                return Err(format!("BF16 tensor len {} not multiple of 2", bytes.len()));
            }
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for c in bytes.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(out)
        }
        other => Err(format!("expected F32/F16/BF16 tensor, got {other:?}")),
    }
}

fn upload_f32_1d(
    ctx: &CudaContext,
    gguf: &GgufModel,
    spec: &Qwen4TensorSpec,
    stream: &CudaStream,
) -> Result<CudaBuffer, String> {
    let raw = tensor_slice(gguf, &spec.name)?;
    let vals = decode_to_f32_vec(spec.ty, raw)?;
    let buf = ctx.alloc_bytes(vals.len() * 4)?;
    buf.upload_async(&vals, stream)?;
    Ok(buf)
}

fn upload_conv1d_f32(
    ctx: &CudaContext,
    gguf: &GgufModel,
    spec: &Qwen4TensorSpec,
    ch_total: usize,
    k_len: usize,
    stream: &CudaStream,
) -> Result<CudaBuffer, String> {
    let raw = tensor_slice(gguf, &spec.name)?;
    let vals = decode_to_f32_vec(spec.ty, raw)?;
    if vals.len() != ch_total * k_len {
        return Err(format!(
            "conv1d {} len {} != {}*{}",
            spec.name,
            vals.len(),
            ch_total,
            k_len
        ));
    }
    let ordered = if !spec.dims.is_empty() && spec.dims[0] as usize == k_len {
        vals
    } else {
        let mut out = vec![0.0f32; ch_total * k_len];
        for ch in 0..ch_total {
            for k in 0..k_len {
                out[ch * k_len + k] = vals[k * ch_total + ch];
            }
        }
        out
    };
    let buf = ctx.alloc_bytes(ordered.len() * 4)?;
    buf.upload_async(&ordered, stream)?;
    Ok(buf)
}

fn repack_q8_0_to_soa(raw: &[u8]) -> Result<Vec<u8>, String> {
    if raw.len() % 34 != 0 {
        return Err(format!("Q8_0 raw len {} not divisible by 34", raw.len()));
    }
    let n_blks = raw.len() / 34;
    let mut out = vec![0u8; raw.len()];
    let (qs_all, d_all) = out.split_at_mut(n_blks * 32);
    for b in 0..n_blks {
        let src = &raw[b * 34..(b + 1) * 34];
        d_all[b * 2..b * 2 + 2].copy_from_slice(&src[0..2]);
        qs_all[b * 32..(b + 1) * 32].copy_from_slice(&src[2..34]);
    }
    Ok(out)
}

fn quantize_bf16_to_q8_0(raw: &[u8], n_rows: usize, n_cols: usize) -> Result<Vec<u8>, String> {
    if n_cols % 32 != 0 {
        return Err(format!("BF16->Q8_0 cols {n_cols} not divisible by 32"));
    }
    let expected = n_rows.saturating_mul(n_cols).saturating_mul(2);
    if raw.len() != expected {
        return Err(format!(
            "BF16->Q8_0 raw len {} != expected {expected}",
            raw.len()
        ));
    }
    let nb = n_cols / 32;
    let mut out = vec![0u8; n_rows * nb * 34];
    let mut tmp = [0.0f32; 32];
    for r in 0..n_rows {
        let row_src = &raw[r * n_cols * 2..(r + 1) * n_cols * 2];
        let row_dst = &mut out[r * nb * 34..(r + 1) * nb * 34];
        for b in 0..nb {
            let blk_src = &row_src[b * 64..(b + 1) * 64];
            let mut amax = 0.0f32;
            for j in 0..32 {
                let v = bf16_to_f32(u16::from_le_bytes([blk_src[j * 2], blk_src[j * 2 + 1]]));
                tmp[j] = v;
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let d = amax / 127.0f32;
            let id = if d > 0.0f32 { 127.0f32 / amax } else { 0.0f32 };
            let dst_blk = &mut row_dst[b * 34..(b + 1) * 34];
            dst_blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
            for j in 0..32 {
                let q = (tmp[j] * id).round().clamp(-127.0f32, 127.0f32) as i8;
                dst_blk[2 + j] = q as u8;
            }
        }
    }
    Ok(out)
}

fn upload_dev_weight(
    ctx: &CudaContext,
    gguf: &GgufModel,
    spec: &Qwen4TensorSpec,
    opt_q8_soa: bool,
    stream: &CudaStream,
) -> Result<DevWeight, String> {
    let raw = tensor_slice(gguf, &spec.name)?;
    let n_cols = spec.dims.first().copied().unwrap_or(1) as usize;
    let n_rows = if spec.dims.len() >= 2 {
        spec.dims[1] as usize
    } else {
        1
    };
    let use_q8_soa = opt_q8_soa && spec.ty == GgmlType::Q8_0 && n_cols % 32 == 0;
    let buf = ctx.alloc_bytes(raw.len())?;
    if use_q8_soa {
        let soa = repack_q8_0_to_soa(raw)?;
        buf.upload_async(&soa, stream)?;
    } else {
        buf.upload_async(raw, stream)?;
    }
    Ok(DevWeight {
        buf,
        ty: spec.ty,
        n_rows,
        n_cols,
        is_q8_soa: use_q8_soa,
    })
}

fn upload_hc_dev_weight(
    ctx: &CudaContext,
    gguf: &GgufModel,
    spec: &Qwen4TensorSpec,
    opt_q8_soa: bool,
    hc_q8: bool,
    allow_soa: bool,
    stream: &CudaStream,
) -> Result<DevWeight, String> {
    let n_cols = spec.dims.first().copied().unwrap_or(1) as usize;
    let n_rows = if spec.dims.len() >= 2 {
        spec.dims[1] as usize
    } else {
        1
    };
    if hc_q8 && spec.ty == GgmlType::BF16 && n_cols % 32 == 0 {
        let raw = tensor_slice(gguf, &spec.name)?;
        let q8 = quantize_bf16_to_q8_0(raw, n_rows, n_cols)?;
        let use_soa = allow_soa && opt_q8_soa;
        let buf = ctx.alloc_bytes(q8.len())?;
        if use_soa {
            let soa = repack_q8_0_to_soa(&q8)?;
            buf.upload_async(&soa, stream)?;
        } else {
            buf.upload_async(&q8, stream)?;
        }
        return Ok(DevWeight {
            buf,
            ty: GgmlType::Q8_0,
            n_rows,
            n_cols,
            is_q8_soa: use_soa,
        });
    }
    upload_dev_weight(ctx, gguf, spec, opt_q8_soa && allow_soa, stream)
}

fn upload_hc_di(
    ctx: &CudaContext,
    gguf: &GgufModel,
    lay: &HcDownInjectLayout,
    opt_q8_soa: bool,
    hc_q8: bool,
    stream: &CudaStream,
) -> Result<HcDownInjectDev, String> {
    match lay {
        HcDownInjectLayout::Split { down, inject } => Ok(HcDownInjectDev::Split {
            down: upload_hc_dev_weight(ctx, gguf, down, opt_q8_soa, hc_q8, true, stream)?,
            inject: upload_hc_dev_weight(ctx, gguf, inject, opt_q8_soa, hc_q8, true, stream)?,
        }),
        HcDownInjectLayout::Fused { down_inject } => Ok(HcDownInjectDev::Fused {
            down_inject: upload_hc_dev_weight(
                ctx,
                gguf,
                down_inject,
                opt_q8_soa,
                hc_q8,
                true,
                stream,
            )?,
        }),
    }
}

fn upload_layer_dev(
    ctx: &CudaContext,
    gguf: &GgufModel,
    cfg: &Qwen4Config,
    spec: &Qwen4LayerTensors,
    opt_q8_soa: bool,
    hc_q8: bool,
    stream: &CudaStream,
) -> Result<Qwen4LayerDev, String> {
    let il = spec.layer;
    let hc_attn_norm = upload_f32_1d(ctx, gguf, &spec.hc_attn_norm, stream)?;
    let hc_attn_di = upload_hc_di(ctx, gguf, &spec.hc_attn_down_inject, opt_q8_soa, hc_q8, stream)?;
    let hc_attn_up =
        upload_hc_dev_weight(ctx, gguf, &spec.hc_attn_up, opt_q8_soa, hc_q8, true, stream)?;
    let hc_ffn_norm = upload_f32_1d(ctx, gguf, &spec.hc_ffn_norm, stream)?;
    let hc_ffn_di = upload_hc_di(ctx, gguf, &spec.hc_ffn_down_inject, opt_q8_soa, hc_q8, stream)?;
    let hc_ffn_up =
        upload_hc_dev_weight(ctx, gguf, &spec.hc_ffn_up, opt_q8_soa, hc_q8, true, stream)?;

    let mixer = match &spec.mixer {
        Qwen4MixerTensors::Gdn(g) => {
            let gdn_slot = cfg
                .gdn_slot_index(il)
                .ok_or_else(|| format!("layer {il} missing gdn_slot_index"))?;
            let qkv_gate = match &g.qkv_gate {
                GdnQkvGateLayout::Split { qkv, gate } => GdnQkvGateDev::Split {
                    qkv: upload_dev_weight(ctx, gguf, qkv, opt_q8_soa, stream)?,
                    gate: upload_dev_weight(ctx, gguf, gate, opt_q8_soa, stream)?,
                },
                GdnQkvGateLayout::Fused { qkv_gate } => GdnQkvGateDev::Fused {
                    qkv_gate: upload_dev_weight(ctx, gguf, qkv_gate, opt_q8_soa, stream)?,
                },
            };
            let beta_alpha = match &g.beta_alpha {
                GdnBetaAlphaLayout::Split { beta, alpha } => GdnBetaAlphaDev::Split {
                    beta: upload_dev_weight(ctx, gguf, beta, opt_q8_soa, stream)?,
                    alpha: upload_dev_weight(ctx, gguf, alpha, opt_q8_soa, stream)?,
                },
                GdnBetaAlphaLayout::Fused { beta_alpha } => GdnBetaAlphaDev::Fused {
                    beta_alpha: upload_dev_weight(ctx, gguf, beta_alpha, opt_q8_soa, stream)?,
                },
            };
            MixerLayerDev::Gdn(GdnLayerDev {
                gdn_slot,
                qkv_gate,
                beta_alpha,
                ssm_conv1d: upload_conv1d_f32(
                    ctx,
                    gguf,
                    &g.ssm_conv1d,
                    cfg.gdn_conv_ch(),
                    cfg.ssm_conv_kernel,
                    stream,
                )?,
                ssm_dt_bias: upload_f32_1d(ctx, gguf, &g.ssm_dt_bias, stream)?,
                ssm_a: upload_f32_1d(ctx, gguf, &g.ssm_a, stream)?,
                ssm_norm: upload_f32_1d(ctx, gguf, &g.ssm_norm, stream)?,
                ssm_out: upload_dev_weight(ctx, gguf, &g.ssm_out, opt_q8_soa, stream)?,
            })
        }
        Qwen4MixerTensors::Qsa(q) => {
            let qsa_slot = cfg
                .qsa_slot_index(il)
                .ok_or_else(|| format!("layer {il} missing qsa_slot_index"))?;
            MixerLayerDev::Qsa(QsaLayerDev {
                qsa_slot,
                attn_q: upload_dev_weight(ctx, gguf, &q.attn_q, opt_q8_soa, stream)?,
                attn_k: upload_dev_weight(ctx, gguf, &q.attn_k, opt_q8_soa, stream)?,
                attn_v: upload_dev_weight(ctx, gguf, &q.attn_v, opt_q8_soa, stream)?,
                attn_output: upload_dev_weight(ctx, gguf, &q.attn_output, opt_q8_soa, stream)?,
                attn_q_norm: upload_f32_1d(ctx, gguf, &q.attn_q_norm, stream)?,
                attn_k_norm: upload_f32_1d(ctx, gguf, &q.attn_k_norm, stream)?,
                idx_q_proj: upload_dev_weight(ctx, gguf, &q.idx_q_proj, opt_q8_soa, stream)?,
                idx_k_proj: upload_dev_weight(ctx, gguf, &q.idx_k_proj, opt_q8_soa, stream)?,
                idx_q_norm: upload_f32_1d(ctx, gguf, &q.idx_q_norm, stream)?,
                idx_k_norm: upload_f32_1d(ctx, gguf, &q.idx_k_norm, stream)?,
            })
        }
    };

    let ple = if let Some(p) = &spec.ple {
        let ple_slot = cfg
            .ple_layers
            .iter()
            .position(|&x| x == il)
            .ok_or_else(|| format!("PLE layer {il} missing from ple_layers"))?;
        Some(PleLayerDev {
            ple_slot,
            ple_key: upload_dev_weight(ctx, gguf, &p.ple_key, opt_q8_soa, stream)?,
            ple_value: upload_dev_weight(ctx, gguf, &p.ple_value, opt_q8_soa, stream)?,
            ple_norm_key: upload_f32_1d(ctx, gguf, &p.ple_norm_key, stream)?,
            ple_norm_query: upload_f32_1d(ctx, gguf, &p.ple_norm_query, stream)?,
            ple_norm_conv: upload_f32_1d(ctx, gguf, &p.ple_norm_conv, stream)?,
            ple_conv1d: upload_conv1d_f32(
                ctx,
                gguf,
                &p.ple_conv1d,
                cfg.hc_dim(),
                cfg.ple_conv_kernel,
                stream,
            )?,
        })
    } else {
        None
    };

    Ok(Qwen4LayerDev {
        layer: il,
        hc_attn_norm,
        hc_attn_di,
        hc_attn_up,
        hc_ffn_norm,
        hc_ffn_di,
        hc_ffn_up,
        mixer,
        ple,
        ffn_gate_inp: upload_dev_weight(ctx, gguf, &spec.ffn_gate_inp, opt_q8_soa, stream)?,
        ffn_gate_inp_shexp: upload_dev_weight(ctx, gguf, &spec.ffn_gate_inp_shexp, opt_q8_soa, stream)?,
        ffn_gate_shexp: upload_dev_weight(ctx, gguf, &spec.ffn_gate_shexp, opt_q8_soa, stream)?,
        ffn_up_shexp: upload_dev_weight(ctx, gguf, &spec.ffn_up_shexp, opt_q8_soa, stream)?,
        ffn_down_shexp: upload_dev_weight(ctx, gguf, &spec.ffn_down_shexp, opt_q8_soa, stream)?,
    })
}

fn open_ple_table(
    gguf: &GgufModel,
    cfg: &Qwen4Config,
    rt_cfg: &Qwen4RuntimeConfig,
) -> Result<Option<PleTable>, String> {
    if cfg.ple_layers.is_empty() || cfg.ple_n_heads == 0 {
        return Ok(None);
    }
    let name = "per_layer_token_embd.weight";
    if gguf.tensor_is_dax(name) || rt_cfg.ple_pin_zone_a {
        return PleTable::from_gguf(gguf, cfg).map_err(|e| e.to_string());
    }
    if let (Some(info), Some((file, off, len))) = (gguf.tensor_info(name), gguf.tensor_file_loc(name)) {
        let cloned = file
            .try_clone()
            .map_err(|e| format!("failed cloning PLE GGUF fd: {e}"))?;
        let tbl = PleTable::from_pread(info.ggml_type, cfg.ple_head_dim, cloned, off, len)
            .map_err(|e| e.to_string())?;
        return Ok(Some(tbl));
    }
    PleTable::from_gguf(gguf, cfg).map_err(|e| e.to_string())
}

impl Qwen4Runtime {
    pub fn load(gguf_path: &Path, device_id: i32) -> Result<Self, String> {
        let rt_cfg = Qwen4RuntimeConfig::from_env()?;
        Self::load_with_config(gguf_path, device_id, rt_cfg)
    }

    pub fn load_with_config(
        gguf_path: &Path,
        device_id: i32,
        rt_cfg: Qwen4RuntimeConfig,
    ) -> Result<Self, String> {
        rt_cfg.validate()?;
        let gguf = GgufModel::open(gguf_path)
            .map_err(|e| format!("failed opening GGUF {}: {e}", gguf_path.display()))?;
        let cfg = Qwen4Config::from_gguf(&gguf).map_err(|e| e.to_string())?;
        let tmap = Qwen4TensorMap::from_gguf(&gguf, &cfg).map_err(|e| e.to_string())?;
        let max_ctx = rt_cfg.max_context.unwrap_or(cfg.context_length);

        let ctx = CudaContext::new(device_id)?;
        let ptx = load_or_compile_qwen4_ptx()?;
        let module = ctx.load_ptx(&ptx)?;
        let k = Kernels::load(&module)?;
        let cublas = CublasHandle::new()?;
        let stream_compute = ctx.new_stream()?;
        let stream_fetch = ctx.new_stream()?;
        let stream_dma = ctx.new_stream()?;
        let stream_engram = ctx.new_stream()?;
        let ev_dma_done = ctx.new_event()?;
        let ev_fetch_done = ctx.new_event()?;
        let ev_ids_done = ctx.new_event()?;
        let ev_x_done = ctx.new_event()?;
        let ev_engram_done = ctx.new_event()?;
        let ev_compute_done = ctx.new_event()?;

        let grids = {
            let iq3s_grid = ctx.alloc_bytes(core::mem::size_of_val(&IQ3S_GRID))?;
            iq3s_grid.upload_async(&IQ3S_GRID, &stream_compute)?;
            let iq3xxs_grid = ctx.alloc_bytes(core::mem::size_of_val(&IQ3XXS_GRID))?;
            iq3xxs_grid.upload_async(&IQ3XXS_GRID, &stream_compute)?;
            let iq2s_grid = ctx.alloc_bytes(core::mem::size_of_val(&IQ2S_GRID))?;
            iq2s_grid.upload_async(&IQ2S_GRID, &stream_compute)?;
            let iq2xs_grid = ctx.alloc_bytes(core::mem::size_of_val(&IQ2XS_GRID))?;
            iq2xs_grid.upload_async(&IQ2XS_GRID, &stream_compute)?;
            let iq2xxs_grid = ctx.alloc_bytes(core::mem::size_of_val(&IQ2XXS_GRID))?;
            iq2xxs_grid.upload_async(&IQ2XXS_GRID, &stream_compute)?;
            let iq1s_grid = ctx.alloc_bytes(core::mem::size_of_val(&IQ1S_GRID))?;
            iq1s_grid.upload_async(&IQ1S_GRID, &stream_compute)?;
            GridTablesDev {
                iq3s_grid,
                iq3xxs_grid,
                iq2s_grid,
                iq2xs_grid,
                iq2xxs_grid,
                iq1s_grid,
            }
        };

        let opt_q8_soa = rt_cfg.opt_gpu_soa;
        let hc_q8 = rt_cfg.hc_q8;
        let token_embd = upload_dev_weight(&ctx, &gguf, &tmap.token_embd, false, &stream_compute)?;
        let output_hc_norm = upload_f32_1d(&ctx, &gguf, &tmap.output_hc_norm, &stream_compute)?;
        let output_hc_down = upload_hc_dev_weight(
            &ctx,
            &gguf,
            &tmap.output_hc_down,
            opt_q8_soa,
            hc_q8,
            true,
            &stream_compute,
        )?;
        let output_hc_up = upload_hc_dev_weight(
            &ctx,
            &gguf,
            &tmap.output_hc_up,
            opt_q8_soa,
            hc_q8,
            true,
            &stream_compute,
        )?;
        let output_weight = upload_dev_weight(&ctx, &gguf, &tmap.output, opt_q8_soa, &stream_compute)?;

        let mut layers = Vec::with_capacity(tmap.layers.len());
        for lspec in &tmap.layers {
            layers.push(upload_layer_dev(
                &ctx,
                &gguf,
                &cfg,
                lspec,
                opt_q8_soa,
                hc_q8,
                &stream_compute,
            )?);
        }

        let (mtp_head, mtp_block) = if let Some(mtp) = &tmap.mtp {
            let enorm = upload_f32_1d(&ctx, &gguf, &mtp.enorm, &stream_compute)?;
            let hnorm = upload_f32_1d(&ctx, &gguf, &mtp.hnorm, &stream_compute)?;
            let eh_w = upload_dev_weight(&ctx, &gguf, &mtp.eh_proj, opt_q8_soa, &stream_compute)?;
            let hc_head_norm = upload_f32_1d(&ctx, &gguf, &mtp.hc_head_norm, &stream_compute)?;
            let hc_head_down = upload_hc_dev_weight(
                &ctx,
                &gguf,
                &mtp.hc_head_down,
                opt_q8_soa,
                hc_q8,
                true,
                &stream_compute,
            )?;
            let hc_head_up = upload_hc_dev_weight(
                &ctx,
                &gguf,
                &mtp.hc_head_up,
                opt_q8_soa,
                hc_q8,
                true,
                &stream_compute,
            )?;
            let head = Qwen4MtpHeadDev::alloc_scratch(
                &ctx,
                &cfg,
                mtp.layer,
                enorm,
                hnorm,
                eh_w.buf,
                eh_w.ty,
                eh_w.is_q8_soa,
                hc_head_norm,
                hc_head_down.buf,
                hc_head_down.ty,
                hc_head_down.is_q8_soa,
                hc_head_up.buf,
                hc_head_up.ty,
                hc_head_up.is_q8_soa,
            )?;
            let blk = upload_layer_dev(
                &ctx,
                &gguf,
                &cfg,
                &mtp.block,
                opt_q8_soa,
                hc_q8,
                &stream_compute,
            )?;
            (Some(head), Some(blk))
        } else {
            (None, None)
        };

        let dflash2 = if let Some(df_path) = &rt_cfg.dflash2_path {
            Some(Dflash2GpuState::load_from_path(
                &ctx,
                df_path,
                &cfg,
                rt_cfg.max_slots,
                max_ctx,
                &stream_compute,
            )?)
        } else {
            None
        };
        let dflash2_tap_layers = dflash2
            .as_ref()
            .map(|d| d.cfg.taps.clone())
            .unwrap_or_else(|| DFLASH2_TAP_LAYERS.to_vec());
        let dflash2_vram_bytes = dflash2.as_ref().map_or(0, Dflash2GpuState::vram_bytes);
        let spec_shadow = if (cfg.has_mtp() && rt_cfg.mtp_draft_len > 0) || dflash2.is_some() {
            Some(MtpSpecShadow::alloc(&ctx, &cfg)?)
        } else {
            None
        };
        let spec_shadows_extra: Vec<Option<MtpSpecShadow>> =
            (1..rt_cfg.max_slots).map(|_| None).collect();
        let spec_shadow_vram_bytes = spec_shadow.as_ref().map_or(0, MtpSpecShadow::vram_bytes);
        let dflash2_graph_headroom_bytes = if dflash2.is_some() {
            288 * 1024 * 1024
        } else {
            0
        };

        let scratch = Qwen4Scratch::alloc(&ctx, &cfg, max_ctx)?;
        let doorbell = DoorbellDev::alloc(&ctx, &cfg)?;
        let l2pf = L2PrefetchTable::build(&ctx, &layers, &stream_compute)?;
        let slot_ptrs = SlotPtrTablesDev::alloc(&ctx, &cfg, rt_cfg.max_slots)?;
        stream_compute.synchronize()?;

        let mut cpu_moe = CpuMoeDispatch::from_gguf(&gguf, &cfg, &rt_cfg, 8)
            .map_err(|e| e.to_string())?;
        let cpu_pool = Qwen4CpuPool::global(rt_cfg.cpu_threads);

        let layouts: Vec<LayerExpertLayout> = cpu_moe
            .layers
            .iter()
            .map(|l| LayerExpertLayout::from_moe_ref(l, rt_cfg.opt_gpu_soa))
            .collect();
        let total_routed_aligned: usize = layouts
            .iter()
            .map(|l| l.slot_stride.saturating_mul(cfg.n_expert))
            .sum();
        let mean_expert_bytes = if layouts.is_empty() {
            0
        } else {
            layouts.iter().map(|l| l.slot_stride).sum::<usize>() / layouts.len()
        };
        let dense_vram_bytes = grids.bytes()
            + token_embd.bytes()
            + output_hc_norm.bytes()
            + output_hc_down.bytes()
            + output_hc_up.bytes()
            + output_weight.bytes()
            + layers.iter().map(Qwen4LayerDev::bytes).sum::<usize>()
            + mtp_head.as_ref().map_or(0, Qwen4MtpHeadDev::vram_bytes)
            + mtp_block.as_ref().map_or(0, Qwen4LayerDev::bytes);

        let use_elastic_kv = rt_cfg.kv_grow
            && !rt_cfg.qsa_kv_host
            && (rt_cfg.max_slots > 1 || max_ctx > QSA_VMM_INIT_TOKENS);
        let plan_max_ctx = if use_elastic_kv {
            max_ctx.min(QSA_VMM_INIT_TOKENS)
        } else {
            max_ctx
        };
        let plan_max_slots = if use_elastic_kv { 1 } else { rt_cfg.max_slots };
        let extra_idx_pool_bytes = if rt_cfg.qsa_kv_host {
            let full_blks = (max_ctx + 3) / 4;
            cfg.n_qsa_total()
                .saturating_mul(rt_cfg.max_slots)
                .saturating_mul(full_blks)
                .saturating_mul(cfg.indexer_key_length * 2)
        } else {
            0
        };
        let aux_scratch_bytes = scratch.vram_bytes()
            + doorbell.vram_bytes()
            + l2pf.vram_bytes()
            + slot_ptrs.vram_bytes()
            + dflash2_vram_bytes
            + spec_shadow_vram_bytes
            + dflash2_graph_headroom_bytes;
        let budget_inp = Qwen4BudgetInput {
            dense_vram_bytes,
            total_routed_bytes: total_routed_aligned,
            mean_expert_bytes,
            total_r4_bytes: if rt_cfg.cpu_r4 {
                tmap.total_routed_bytes.min(rt_cfg.r4_max_mib * 1024 * 1024)
            } else {
                0
            },
            ple_table_bytes: tmap.ple_table_bytes,
            max_context: plan_max_ctx,
            max_slots: plan_max_slots,
            kv_quant: rt_cfg.kv_quant,
            qsa_kv_host: rt_cfg.qsa_kv_host,
            ple_pin_zone_a: rt_cfg.ple_pin_zone_a,
            vram_cap_bytes: rt_cfg.vram_cap_mib * 1024 * 1024,
            zone_a_cap_bytes: rt_cfg.zone_a_cap_mib * 1024 * 1024,
            vcache_override_bytes: rt_cfg.vram_cache_mib.map(|m| m * 1024 * 1024),
            scratch_vram_bytes: aux_scratch_bytes.saturating_add(extra_idx_pool_bytes),
            cuda_context_overhead_bytes: DEFAULT_CUDA_CONTEXT_OVERHEAD_MIB * 1024 * 1024,
        };
        let mut vram_plan = plan_qwen4_vram_budget(&cfg, &budget_inp)?;

        let prefer_numa = match rt_cfg.numa_node0 {
            crate::config::NumaNode0Policy::Off => None,
            crate::config::NumaNode0Policy::Preferred | crate::config::NumaNode0Policy::Bind => {
                Some(0u32)
            }
        };
        let mut slots = Vec::with_capacity(rt_cfg.max_slots);
        for sid in 0..rt_cfg.max_slots {
            slots.push(Qwen4SlotState::alloc_with_elastic(
                &ctx,
                &cfg,
                sid,
                max_ctx,
                rt_cfg.qsa_kv_host,
                use_elastic_kv,
                prefer_numa,
                &stream_compute,
            )?);
        }
        stream_compute.synchronize()?;

        if !vram_plan.full_resident_moe && rt_cfg.cpu_r4 && rt_cfg.r4_eager {
            let _ = cpu_moe.prewarm_r4_zone_a(cpu_pool);
        }

        let actual_slots_vram: usize = slots.iter().map(Qwen4SlotState::vram_bytes).sum();
        let fixed_actual = dense_vram_bytes
            .saturating_add(actual_slots_vram)
            .saturating_add(aux_scratch_bytes)
            .saturating_add(vram_plan.cuda_overhead_bytes);
        let avail_actual = vram_plan.vram_cap_bytes.saturating_sub(fixed_actual);
        let vcache_budget = if vram_plan.full_resident_moe {
            vram_plan.vcache_vram_bytes
        } else if let Some(req_mib) = rt_cfg.vram_cache_mib {
            (req_mib * 1024 * 1024).min(avail_actual)
        } else {
            avail_actual
        };
        let use_vmm_vcache = !vram_plan.full_resident_moe
            && use_elastic_kv
            && slots.iter().any(|s| s.qsa_kv.is_vmm_elastic());

        let mut vcache = Qwen4Vcache::new_with_vmm(
            &ctx,
            &cfg,
            &cpu_moe.layers,
            vcache_budget,
            vram_plan.full_resident_moe,
            rt_cfg.opt_gpu_soa,
            rt_cfg.deterministic,
            use_vmm_vcache,
        )?;
        vcache.set_max_swaps_per_token(rt_cfg.vcache_max_swaps);
        let profile_counts = rt_cfg.expert_profile_path.as_ref().and_then(|p| {
            Qwen4Vcache::load_profile_counts(p, cfg.n_layer_all * cfg.n_expert)
        });
        let d_dim = cfg.n_embd;
        let ff_dim = cfg.n_ff_exp;
        let r4_preload = cpu_moe.r4_store();
        vcache.preload_and_repack(
            &ctx,
            &cpu_moe.layers,
            profile_counts.as_deref(),
            r4_preload.as_deref(),
            &stream_dma,
            |_il, ptrs, lay, st| Self::repack_expert_slot_soa16(&k, d_dim, ff_dim, ptrs, lay, st),
        )?;
        vcache.sync_device_tables(&stream_dma)?;
        stream_dma.synchronize()?;

        vram_plan.kv_vram_bytes = slots
            .iter()
            .map(|s| s.qsa_kv.vram_bytes() + s.qsa_idx_pool.vram_bytes())
            .sum();
        vram_plan.vcache_vram_bytes = vcache.vram_bytes();
        vram_plan.vcache_slots = vcache.total_slots;
        vram_plan.total_vram_bytes = fixed_actual.saturating_add(vram_plan.vcache_vram_bytes);

        let ple_cfg = PleHashConfig::from_config(&cfg);
        let ple_table = open_ple_table(&gguf, &cfg, &rt_cfg)?;
        let vocab_size = cfg.vocab_size;
        let n_expert_used = cfg.n_expert_used;
        let ple_n_heads = cfg.ple_n_heads;
        let deterministic = rt_cfg.deterministic;
        let expert_profile_path = rt_cfg.expert_profile_path.clone();

        let mut rt = Self {
            ctx,
            _module: module,
            k,
            cublas,
            stream_compute,
            stream_fetch,
            stream_dma,
            stream_engram,
            ev_dma_done,
            ev_fetch_done,
            ev_ids_done,
            ev_x_done,
            ev_engram_done,
            ev_compute_done,
            cfg,
            rt_cfg,
            variant: tmap.variant,
            vram_plan,
            max_ctx,
            vocab_size,
            deterministic,
            has_pending_promote: false,
            capture_dflash2_taps: dflash2.is_some(),
            last_logits_m: 0,
            expert_profile_path,
            _gguf: gguf,
            grids,
            token_embd,
            output_hc_norm,
            output_hc_down,
            output_hc_up,
            output_weight,
            layers,
            mtp_head,
            mtp_block,
            dflash2,
            dflash2_tap_layers,
            scratch,
            doorbell,
            l2pf,
            slot_ptrs,
            slots,
            checkpoints: GdnCheckpointPool::new(DEFAULT_CHECKPOINT_POOL_BYTES),
            spec_shadow,
            spec_shadows_extra,
            vcache,
            dax_window: DaxDirectWindow::new(),
            cpu_moe,
            cpu_pool,
            ple_cfg,
            ple_table,
            graphs: DecodeGraphs::new(),
            dec_ids: Vec::with_capacity(n_expert_used * crate::runtime::DECODE_BATCH_MAX),
            dec_wts: Vec::with_capacity(n_expert_used * crate::runtime::DECODE_BATCH_MAX),
            dec_cpu_jobs: Vec::with_capacity(n_expert_used * crate::runtime::DECODE_BATCH_MAX),
            dec_gpu_hits_m1: Vec::with_capacity(n_expert_used),
            dec_missed_eids: Vec::with_capacity(n_expert_used * crate::runtime::DECODE_BATCH_MAX),
            ple_window_buf: Vec::with_capacity(crate::runtime::PREFILL_CHUNK_MAX + 8),
            ple_row_ids_buf: Vec::with_capacity(crate::runtime::PREFILL_CHUNK_MAX * ple_n_heads.max(1)),
            stats: Qwen4Stats::default(),
        };
        rt.sync_slot_ptr_tables(&rt.stream_compute)?;
        rt.stream_compute.synchronize()?;
        rt.cpu_moe
            .sync_warm_residency(|il, eid| rt.vcache.peek(il, eid).is_some());
        Ok(rt)
    }
}
