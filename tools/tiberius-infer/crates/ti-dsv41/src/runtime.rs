//! Hybrid `sm_75` GPU + 12-core Cascade Lake AVX-512 + `fsdax` Optane runtime for `DeepSeek-V4.1-Flash`.

use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

use ti_cuda::{
    CublasHandle, CudaBuffer, CudaContext, CudaFunction, CudaModule, CudaPinnedBuffer, CudaStream,
    CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_32F,
};
use ti_format::gguf::{GgmlType, GgufModel};

use crate::config::Dsv41Config;
use crate::cpu_iq::Dsv41CpuPool;
use crate::engram::{engram_hash_sequence, gather_engram_rows_f32};
use crate::kv::{Dsv41KvCache, DSV41_COMP_STRIDE, DSV41_HEAD_DIM, DSV41_IDX_DIM};
use crate::moe::CpuMoeExperts;
use crate::ptx::load_or_compile_dsv41_ptx;
use crate::quants::dequantize_row_q5_k;

const DEFAULT_CUBLAS_PATH: &str =
    "/nix/store/ihwlr6nicwzklmildgisw07227iccl9v-cuda12.9-libcublas-12.9.1.4-lib/lib/libcublas.so.12";

const FP16_STAGE_BYTES: usize = 80 * 1024 * 1024;
const DEFAULT_MAX_CHUNK: usize = 64;

#[derive(Clone, Copy)]
struct DevWeight {
    buf_idx: usize,
    ty: GgmlType,
    n_out: usize,
    k_in: usize,
}

struct TrunkLayer {
    attn_norm: DevWeight,
    attn_sinks: DevWeight,
    wq_a: DevWeight,
    attn_q_a_norm: DevWeight,
    wq_b: DevWeight,
    wkv: DevWeight,
    attn_kv_a_norm: DevWeight,
    wo_a: DevWeight,
    wo_b: DevWeight,
    hc_attn_fn: DevWeight,
    hc_attn_base: DevWeight,
    hc_attn_scale: DevWeight,
    hc_ffn_fn: DevWeight,
    hc_ffn_base: DevWeight,
    hc_ffn_scale: DevWeight,
    ffn_norm: DevWeight,
    ffn_gate_inp: DevWeight,
    exp_probs_b: DevWeight,
    ffn_gate_shexp: DevWeight,
    ffn_up_shexp: DevWeight,
    ffn_down_shexp: DevWeight,

    attn_comp_wkv: Option<DevWeight>,
    attn_comp_wgate: Option<DevWeight>,
    attn_comp_norm: Option<DevWeight>,
    indexer_attn_k: Option<DevWeight>,
    indexer_k_norm: Option<DevWeight>,
    indexer_attn_q_b: Option<DevWeight>,
    indexer_proj: Option<DevWeight>,

    engram_kv: Option<DevWeight>,
    engram_gate: Option<DevWeight>,
}

struct Kernels {
    gemv_q5_k_f32: CudaFunction,
    grouped_gemv_q5_k_f32: CudaFunction,
    dequant_q5_k_f16: CudaFunction,
    gemv_q8_0_f32: CudaFunction,
    dequant_q8_0_f16: CudaFunction,
    gemv_bf16_f32: CudaFunction,
    dequant_bf16_f16: CudaFunction,
    gemv_f32_f32: CudaFunction,
    f32_to_f16: CudaFunction,
    rms_norm_f32: CudaFunction,
    rope_dsv41: CudaFunction,
    hc_init: CudaFunction,
    hc_mix_sinkhorn: CudaFunction,
    hc_pre: CudaFunction,
    hc_post: CudaFunction,
    engram_apply: CudaFunction,
    swiglu_clamp: CudaFunction,
    add_inplace: CudaFunction,
    scale_inplace: CudaFunction,
    moe_route: CudaFunction,
    kv_write_raw_f16: CudaFunction,
    compress_r2_finish: CudaFunction,
    pack_comp_cache_f16: CudaFunction,
    lightning_indexer_score: CudaFunction,
    cand_pool_topk: CudaFunction,
    indexer_topk_sort: CudaFunction,
    dsv41_attn_f16: CudaFunction,
}

impl Kernels {
    fn load(m: &CudaModule) -> Result<Self, String> {
        Ok(Self {
            gemv_q5_k_f32: m.function("k_gemv_q5_k_f32")?,
            grouped_gemv_q5_k_f32: m.function("k_grouped_gemv_q5_k_f32")?,
            dequant_q5_k_f16: m.function("k_dequant_q5_k_f16")?,
            gemv_q8_0_f32: m.function("k_gemv_q8_0_f32")?,
            dequant_q8_0_f16: m.function("k_dequant_q8_0_f16")?,
            gemv_bf16_f32: m.function("k_gemv_bf16_f32")?,
            dequant_bf16_f16: m.function("k_dequant_bf16_f16")?,
            gemv_f32_f32: m.function("k_gemv_f32_f32")?,
            f32_to_f16: m.function("k_f32_to_f16")?,
            rms_norm_f32: m.function("k_rms_norm_f32")?,
            rope_dsv41: m.function("k_rope_dsv41")?,
            hc_init: m.function("k_hc_init")?,
            hc_mix_sinkhorn: m.function("k_hc_mix_sinkhorn")?,
            hc_pre: m.function("k_hc_pre")?,
            hc_post: m.function("k_hc_post")?,
            engram_apply: m.function("k_engram_apply")?,
            swiglu_clamp: m.function("k_swiglu_clamp")?,
            add_inplace: m.function("k_add_inplace")?,
            scale_inplace: m.function("k_scale_inplace")?,
            moe_route: m.function("k_moe_route")?,
            kv_write_raw_f16: m.function("k_kv_write_raw_f16")?,
            compress_r2_finish: m.function("k_compress_r2_finish")?,
            pack_comp_cache_f16: m.function("k_pack_comp_cache_f16")?,
            lightning_indexer_score: m.function("k_lightning_indexer_score")?,
            cand_pool_topk: m.function("k_cand_pool_topk")?,
            indexer_topk_sort: m.function("k_indexer_topk_sort")?,
            dsv41_attn_f16: m.function("k_dsv41_attn_f16")?,
        })
    }
}

pub struct Dsv41Runtime {
    pub cfg: Dsv41Config,
    pub max_chunk: usize,
    pub max_ctx: usize,
    pub model: GgufModel,
    moe: CpuMoeExperts,
    pool: &'static Dsv41CpuPool,

    // Order matters: drop CUDA objects BEFORE ctx!
    _cublas: CublasHandle,
    stream: CudaStream,
    kernels: Kernels,
    _module: CudaModule,
    weight_bufs: Vec<CudaBuffer>,
    pub kv: Dsv41KvCache,

    // Trunk layer descriptors & output head
    layers: Vec<TrunkLayer>,
    output_norm: DevWeight,
    output_weight: DevWeight,

    // Activation & staging buffers
    w_f16_stage: CudaBuffer,
    x_f16_stage: CudaBuffer,
    inp_l: CudaBuffer,
    residual: CudaBuffer,
    cur_f32: CudaBuffer,
    hc_flat: CudaBuffer,
    hc_mixes: CudaBuffer,
    attn_pre: CudaBuffer,
    attn_post: CudaBuffer,
    attn_comb: CudaBuffer,
    pre_prev: CudaBuffer,
    ffn_post: CudaBuffer,
    ffn_comb: CudaBuffer,
    qr: CudaBuffer,
    q: CudaBuffer,
    kv_cur: CudaBuffer,
    attn_out: CudaBuffer,
    oa: CudaBuffer,
    comp_kv: CudaBuffer,
    comp_score: CudaBuffer,
    comp_latent: CudaBuffer,
    ik_buf: CudaBuffer,
    iq_buf: CudaBuffer,
    iw_buf: CudaBuffer,
    idx_scores: CudaBuffer,
    cand_blocks: CudaBuffer,
    topk_idx: [CudaBuffer; 8], // keyed by idx_source slot
    shexp_gate: CudaBuffer,
    shexp_up: CudaBuffer,
    moe_logits: CudaBuffer,
    dev_topk_ids: CudaBuffer,
    dev_topk_weights: CudaBuffer,
    dev_moe_out: CudaBuffer,
    dev_logits: CudaBuffer,
    dev_pos: CudaBuffer,
    dev_comp_pos: CudaBuffer,
    dev_n_vis_r2: CudaBuffer,
    dev_n_vis_r1: CudaBuffer,
    engram_rows_dev: Vec<CudaBuffer>,
    engram_kv_proj: CudaBuffer,

    // Pinned host staging
    pin_ids: CudaPinnedBuffer,
    pin_weights: CudaPinnedBuffer,
    pin_cur: CudaPinnedBuffer,
    pin_moe_out: CudaPinnedBuffer,
    host_emb: Vec<f32>,
    host_engram_rows: Vec<f32>,
    host_engram_ids: Vec<u32>,
    host_logits: Vec<f32>,

    pub trunk_vram_bytes: usize,
    pub ctx: CudaContext,
}

#[inline]
fn div_ceil(a: usize, b: usize) -> u32 {
    ((a + b - 1) / b) as u32
}

fn dsv4_rope_attn_factor(freq_scale: f32, ext_factor: f32) -> f32 {
    if ext_factor == 0.0 {
        1.0
    } else {
        1.0 / (1.0 + 0.1 * (1.0 / freq_scale).ln())
    }
}

impl Dsv41Runtime {
    pub fn load(model_path: &Path, max_ctx: usize) -> Result<Self, String> {
        let t0 = Instant::now();
        if std::env::var("CUDA_DRIVER_LIB").unwrap_or_default().is_empty() {
            for cand in [
                "/run/opengl-driver/lib/libcuda.so.1",
                "/nix/store/ss98wc4qpvf7f3p0xkv9f4hyhli5i1g5-nvidia-x11-595.71.05/lib/libcuda.so.1",
            ] {
                if Path::new(cand).exists() {
                    std::env::set_var("CUDA_DRIVER_LIB", cand);
                    break;
                }
            }
        }
        if std::env::var("CUBLAS_LIB").unwrap_or_default().is_empty()
            && Path::new(DEFAULT_CUBLAS_PATH).exists()
        {
            std::env::set_var("CUBLAS_LIB", DEFAULT_CUBLAS_PATH);
        }

        let model = GgufModel::open(model_path)
            .map_err(|e| format!("failed opening GGUF {}: {e}", model_path.display()))?;
        let cfg = Dsv41Config::from_gguf(&model)
            .map_err(|e| format!("failed parsing dsv41 config: {e}"))?;

        let ctx = CudaContext::new(0)?;
        ctx.set_current()?;
        let stream = ctx.new_stream()?;
        let ptx = load_or_compile_dsv41_ptx()?;
        let module = ctx.load_ptx(&ptx)?;
        let kernels = Kernels::load(&module)?;
        let cublas = CublasHandle::new()?;

        let max_chunk = DEFAULT_MAX_CHUNK;
        let moe = CpuMoeExperts::from_gguf(&model, &cfg, max_chunk)
            .map_err(|e| format!("failed initializing CpuMoeExperts: {e}"))?;
        let pool = Dsv41CpuPool::global(12);

        let mut weight_bufs = Vec::new();
        let mut trunk_vram_bytes = 0usize;

        let upload = |name: &str, bufs: &mut Vec<CudaBuffer>, vram_sum: &mut usize| -> Result<DevWeight, String> {
            let info = model
                .tensor_info(name)
                .ok_or_else(|| format!("missing tensor {name}"))?;
            let raw = model
                .tensor_bytes(name)
                .ok_or_else(|| format!("missing bytes for {name}"))?;
            let k_in = info.dims[0] as usize;
            let n_out: usize = info.dims[1..].iter().map(|&x| x as usize).product::<usize>().max(1);
            let buf = ctx.alloc_bytes(raw.len())?;
            buf.upload_async(raw, &stream)?;
            *vram_sum += buf.bytes();
            let buf_idx = bufs.len();
            bufs.push(buf);
            Ok(DevWeight {
                buf_idx,
                ty: info.ggml_type,
                n_out,
                k_in,
            })
        };

        let output_norm = upload("output_norm.weight", &mut weight_bufs, &mut trunk_vram_bytes)?;
        let output_weight = upload("output.weight", &mut weight_bufs, &mut trunk_vram_bytes)?;
        let tok_info = model
            .tensor_info("token_embd.weight")
            .ok_or("missing token_embd.weight")?;
        let vocab_size = tok_info.dims[1] as usize;

        let mut layers = Vec::with_capacity(cfg.block_count);
        for il in 0..cfg.block_count {
            let opt_up = |suffix: &str, present: bool, bufs: &mut Vec<CudaBuffer>, vram: &mut usize| -> Result<Option<DevWeight>, String> {
                if !present {
                    return Ok(None);
                }
                let name = format!("blk.{il}.{suffix}");
                Ok(Some(upload(&name, bufs, vram)?))
            };
            let is_kv_src = cfg.kv_src[il] == il as i32;
            let is_idx_src = cfg.topk_src[il] == il as i32;
            let has_engram = cfg.engram_index(il).is_some();
            let ratio = cfg.compress_ratios[il];

            layers.push(TrunkLayer {
                attn_norm: upload(&format!("blk.{il}.attn_norm.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                attn_sinks: upload(&format!("blk.{il}.attn_sinks.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                wq_a: upload(&format!("blk.{il}.attn_q_a.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                attn_q_a_norm: upload(&format!("blk.{il}.attn_q_a_norm.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                wq_b: upload(&format!("blk.{il}.attn_q_b.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                wkv: upload(&format!("blk.{il}.attn_kv.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                attn_kv_a_norm: upload(&format!("blk.{il}.attn_kv_a_norm.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                wo_a: upload(&format!("blk.{il}.attn_output_a.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                wo_b: upload(&format!("blk.{il}.attn_output_b.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                hc_attn_fn: upload(&format!("blk.{il}.hc_attn_fn.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                hc_attn_base: upload(&format!("blk.{il}.hc_attn_base.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                hc_attn_scale: upload(&format!("blk.{il}.hc_attn_scale.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                hc_ffn_fn: upload(&format!("blk.{il}.hc_ffn_fn.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                hc_ffn_base: upload(&format!("blk.{il}.hc_ffn_base.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                hc_ffn_scale: upload(&format!("blk.{il}.hc_ffn_scale.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                ffn_norm: upload(&format!("blk.{il}.ffn_norm.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                ffn_gate_inp: upload(&format!("blk.{il}.ffn_gate_inp.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                exp_probs_b: upload(&format!("blk.{il}.exp_probs_b.bias"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                ffn_gate_shexp: upload(&format!("blk.{il}.ffn_gate_shexp.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                ffn_up_shexp: upload(&format!("blk.{il}.ffn_up_shexp.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,
                ffn_down_shexp: upload(&format!("blk.{il}.ffn_down_shexp.weight"), &mut weight_bufs, &mut trunk_vram_bytes)?,

                attn_comp_wkv: opt_up("attn_compressor_kv.weight", is_kv_src, &mut weight_bufs, &mut trunk_vram_bytes)?,
                attn_comp_wgate: opt_up("attn_compressor_gate.weight", is_kv_src && ratio > 1, &mut weight_bufs, &mut trunk_vram_bytes)?,
                attn_comp_norm: opt_up("attn_compressor_norm.weight", is_kv_src, &mut weight_bufs, &mut trunk_vram_bytes)?,
                indexer_attn_k: opt_up("indexer.attn_k.weight", is_kv_src, &mut weight_bufs, &mut trunk_vram_bytes)?,
                indexer_k_norm: opt_up("indexer.k_norm.weight", is_kv_src, &mut weight_bufs, &mut trunk_vram_bytes)?,
                indexer_attn_q_b: opt_up("indexer.attn_q_b.weight", is_idx_src, &mut weight_bufs, &mut trunk_vram_bytes)?,
                indexer_proj: opt_up("indexer.proj.weight", is_idx_src, &mut weight_bufs, &mut trunk_vram_bytes)?,

                engram_kv: opt_up("engram_kv.weight", has_engram, &mut weight_bufs, &mut trunk_vram_bytes)?,
                engram_gate: opt_up("engram_gate.weight", has_engram, &mut weight_bufs, &mut trunk_vram_bytes)?,
            });
        }

        let raw_ring_size = cfg.sliding_window + max_chunk + 32;
        let mut kv = Dsv41KvCache::new(&ctx, max_ctx, raw_ring_size)?;
        kv.reset(&stream)?;

        let d = cfg.n_embd;
        let hc = cfg.hc_mult;
        let n_head = cfg.n_head;
        let ff_exp = cfg.n_ff_exp;
        let n_eng_cols = cfg.ple_n_heads * cfg.ple_head_dim;
        let ple_n_heads = cfg.ple_n_heads.max(1);

        let w_f16_stage = ctx.alloc_bytes(FP16_STAGE_BYTES)?;
        let x_f16_stage = ctx.alloc_bytes(max_chunk * (n_head * DSV41_HEAD_DIM) * 2)?;
        let inp_l = ctx.alloc_bytes(max_chunk * hc * d * 4)?;
        let residual = ctx.alloc_bytes(max_chunk * hc * d * 4)?;
        let cur_f32 = ctx.alloc_bytes(max_chunk * (n_head * DSV41_HEAD_DIM).max(hc * d) * 4)?;
        let hc_flat = ctx.alloc_bytes(max_chunk * hc * d * 4)?;
        let hc_mixes = ctx.alloc_bytes(max_chunk * (2 + hc) * hc * 4)?;
        let attn_pre = ctx.alloc_bytes(max_chunk * hc * 4)?;
        let attn_post = ctx.alloc_bytes(max_chunk * hc * 4)?;
        let attn_comb = ctx.alloc_bytes(max_chunk * hc * hc * 4)?;
        let pre_prev = ctx.alloc_bytes(max_chunk * hc * 4)?;
        let ffn_post = ctx.alloc_bytes(max_chunk * hc * 4)?;
        let ffn_comb = ctx.alloc_bytes(max_chunk * hc * hc * 4)?;
        let qr = ctx.alloc_bytes(max_chunk * cfg.n_lora_q * 4)?;
        let q = ctx.alloc_bytes(max_chunk * n_head * DSV41_HEAD_DIM * 4)?;
        let kv_cur = ctx.alloc_bytes(max_chunk * DSV41_HEAD_DIM * 4)?;
        let attn_out = ctx.alloc_bytes(max_chunk * n_head * DSV41_HEAD_DIM * 4)?;
        let oa = ctx.alloc_bytes(max_chunk * cfg.o_group_count * cfg.o_lora_rank * 4)?;
        let comp_kv = ctx.alloc_bytes(max_chunk * DSV41_HEAD_DIM * 4)?;
        let comp_score = ctx.alloc_bytes(max_chunk * DSV41_HEAD_DIM * 4)?;
        let comp_latent = ctx.alloc_bytes(max_chunk * DSV41_HEAD_DIM * 4)?;
        let ik_buf = ctx.alloc_bytes(max_chunk * DSV41_IDX_DIM * 4)?;
        let iq_buf = ctx.alloc_bytes(max_chunk * cfg.indexer_head_count * DSV41_IDX_DIM * 4)?;
        let iw_buf = ctx.alloc_bytes(max_chunk * cfg.indexer_head_count * 4)?;
        let idx_scores = ctx.alloc_bytes(max_chunk * max_ctx * 4)?;
        let cand_blocks = ctx.alloc_bytes(max_chunk * cfg.cand_topk_blocks * 4)?;
        let topk_idx = [
            ctx.alloc_bytes(max_chunk * cfg.indexer_top_k * 4)?,
            ctx.alloc_bytes(max_chunk * cfg.indexer_top_k * 4)?,
            ctx.alloc_bytes(max_chunk * cfg.indexer_top_k * 4)?,
            ctx.alloc_bytes(max_chunk * cfg.indexer_top_k * 4)?,
            ctx.alloc_bytes(max_chunk * cfg.indexer_top_k * 4)?,
            ctx.alloc_bytes(max_chunk * cfg.indexer_top_k * 4)?,
            ctx.alloc_bytes(max_chunk * cfg.indexer_top_k * 4)?,
            ctx.alloc_bytes(max_chunk * cfg.indexer_top_k * 4)?,
        ];
        let shexp_gate = ctx.alloc_bytes(max_chunk * ff_exp * 4)?;
        let shexp_up = ctx.alloc_bytes(max_chunk * ff_exp * 4)?;
        let moe_logits = ctx.alloc_bytes(max_chunk * cfg.n_expert * 4)?;
        let dev_topk_ids = ctx.alloc_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let dev_topk_weights = ctx.alloc_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let dev_moe_out = ctx.alloc_bytes(max_chunk * d * 4)?;
        let dev_logits = ctx.alloc_bytes(vocab_size * 4)?;
        let dev_pos = ctx.alloc_bytes(max_chunk * 4)?;
        let dev_comp_pos = ctx.alloc_bytes(max_chunk * 4)?;
        let dev_n_vis_r2 = ctx.alloc_bytes(max_chunk * 4)?;
        let dev_n_vis_r1 = ctx.alloc_bytes(max_chunk * 4)?;
        let mut engram_rows_dev = Vec::with_capacity(cfg.ple_layers.len());
        for _ in 0..cfg.ple_layers.len() {
            engram_rows_dev.push(ctx.alloc_bytes(max_chunk * n_eng_cols.max(1) * 4)?);
        }
        let engram_kv_proj = ctx.alloc_bytes(max_chunk * (hc + 1) * d * 4)?;

        let pin_ids = ctx.alloc_pinned_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let pin_weights = ctx.alloc_pinned_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let pin_cur = ctx.alloc_pinned_bytes(max_chunk * d * 4)?;
        let pin_moe_out = ctx.alloc_pinned_bytes(max_chunk * d * 4)?;

        stream.synchronize()?;
        eprintln!(
            "[ti-dsv41] loaded {} in {:.2}s (trunk={:.3} GiB, kv={:.1} MiB)",
            model_path.display(),
            t0.elapsed().as_secs_f64(),
            (trunk_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            (kv.total_vram_bytes() as f64) / (1024.0 * 1024.0)
        );

        Ok(Self {
            cfg,
            max_chunk,
            max_ctx,
            model,
            moe,
            pool,
            _cublas: cublas,
            stream,
            kernels,
            _module: module,
            weight_bufs,
            kv,
            layers,
            output_norm,
            output_weight,
            w_f16_stage,
            x_f16_stage,
            inp_l,
            residual,
            cur_f32,
            hc_flat,
            hc_mixes,
            attn_pre,
            attn_post,
            attn_comb,
            pre_prev,
            ffn_post,
            ffn_comb,
            qr,
            q,
            kv_cur,
            attn_out,
            oa,
            comp_kv,
            comp_score,
            comp_latent,
            ik_buf,
            iq_buf,
            iw_buf,
            idx_scores,
            cand_blocks,
            topk_idx,
            shexp_gate,
            shexp_up,
            moe_logits,
            dev_topk_ids,
            dev_topk_weights,
            dev_moe_out,
            dev_logits,
            dev_pos,
            dev_comp_pos,
            dev_n_vis_r2,
            dev_n_vis_r1,
            engram_rows_dev,
            engram_kv_proj,
            pin_ids,
            pin_weights,
            pin_cur,
            pin_moe_out,
            host_emb: vec![0.0; max_chunk * d],
            host_engram_rows: vec![0.0; max_chunk * n_eng_cols.max(1)],
            host_engram_ids: vec![0; max_chunk * ple_n_heads],
            host_logits: vec![0.0; vocab_size],
            trunk_vram_bytes,
            ctx,
        })
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.kv.reset(&self.stream)
    }

    fn idx_slot_for_src(src_layer: i32) -> usize {
        match src_layer {
            2 => 0,
            8 => 1,
            14 => 2,
            20 => 3,
            24 => 4,
            28 => 5,
            32 => 6,
            36 => 7,
            _ => unreachable!("bad idx src {src_layer}"),
        }
    }

    fn matmul(&self, w: DevWeight, x_dev: u64, y_dev: u64, m: usize, force_gemv: bool) -> Result<(), String> {
        let mut w_ptr = self.weight_bufs[w.buf_idx].as_device_ptr();
        let mut x_ptr = x_dev;
        let mut y_ptr = y_dev;
        let mut m_i = m as i32;
        let mut n_i = w.n_out as i32;
        let mut k_i = w.k_in as i32;

        if m <= 16 || force_gemv {
            let func = match w.ty {
                GgmlType::Q5_K => &self.kernels.gemv_q5_k_f32,
                GgmlType::Q8_0 => &self.kernels.gemv_q8_0_f32,
                GgmlType::BF16 => &self.kernels.gemv_bf16_f32,
                GgmlType::F32 => &self.kernels.gemv_f32_f32,
                other => return Err(format!("unsupported matmul weight type {other:?}")),
            };
            unsafe {
                func.launch(
                    (div_ceil(w.n_out, 4), m as u32, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_ptr as *mut _ as *mut c_void,
                        &mut x_ptr as *mut _ as *mut c_void,
                        &mut y_ptr as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )
            }
        } else {
            // Convert activations to FP16
            let mut x_f16_ptr = self.x_f16_stage.as_device_ptr();
            let mut total_x = (m * w.k_in) as i32;
            unsafe {
                self.kernels.f32_to_f16.launch(
                    (div_ceil(m * w.k_in, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut x_ptr as *mut _ as *mut c_void,
                        &mut x_f16_ptr as *mut _ as *mut c_void,
                        &mut total_x as *mut _ as *mut c_void,
                    ],
                )?;
            }

            let row_w_bytes = w.ty.nbytes(w.k_in).map_err(|e| e.to_string())?;
            let max_rows_stage = (FP16_STAGE_BYTES / (w.k_in * 2)).max(1);
            let mut row_off = 0usize;
            while row_off < w.n_out {
                let n_sub = (w.n_out - row_off).min(max_rows_stage);
                let mut w_sub = w_ptr + (row_off * row_w_bytes) as u64;
                let mut w_f16_ptr = self.w_f16_stage.as_device_ptr();
                let mut n_sub_i = n_sub as i32;
                match w.ty {
                    GgmlType::Q5_K => unsafe {
                        let nb = w.k_in >> 8;
                        self.kernels.dequant_q5_k_f16.launch(
                            (div_ceil(n_sub * nb, 4), 1, 1),
                            (128, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut w_sub as *mut _ as *mut c_void,
                                &mut w_f16_ptr as *mut _ as *mut c_void,
                                &mut n_sub_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::Q8_0 => unsafe {
                        let nb = w.k_in >> 5;
                        self.kernels.dequant_q8_0_f16.launch(
                            (div_ceil(n_sub * nb, 4), 1, 1),
                            (128, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut w_sub as *mut _ as *mut c_void,
                                &mut w_f16_ptr as *mut _ as *mut c_void,
                                &mut n_sub_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::BF16 => unsafe {
                        let mut elems = (n_sub * w.k_in) as i32;
                        self.kernels.dequant_bf16_f16.launch(
                            (div_ceil(n_sub * w.k_in, 256), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut w_sub as *mut _ as *mut c_void,
                                &mut w_f16_ptr as *mut _ as *mut c_void,
                                &mut elems as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::F32 => {
                        return self.matmul(w, x_dev, y_dev, m, true);
                    }
                    other => return Err(format!("unsupported batched weight type {other:?}")),
                }

                let c_sub = y_dev + (row_off * 4) as u64;
                self._cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n_sub,
                    m,
                    w.k_in,
                    1.0,
                    w_f16_ptr,
                    w.k_in,
                    0,
                    x_f16_ptr,
                    w.k_in,
                    0,
                    0.0,
                    c_sub,
                    CUDA_R_32F,
                    w.n_out,
                    0,
                    1,
                    &self.stream,
                )?;
                row_off += n_sub;
            }
            Ok(())
        }
    }

    fn rms_norm(&self, x_dev: u64, w_dev: u64, y_dev: u64, rows: usize, dim: usize) -> Result<(), String> {
        let mut x = x_dev;
        let mut w = w_dev;
        let mut y = y_dev;
        let mut r = rows as i32;
        let mut d = dim as i32;
        let mut eps = self.cfg.rms_eps;
        unsafe {
            self.kernels.rms_norm_f32.launch(
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut w as *mut _ as *mut c_void,
                    &mut y as *mut _ as *mut c_void,
                    &mut r as *mut _ as *mut c_void,
                    &mut d as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn apply_rope(
        &self,
        x_dev: u64,
        pos_dev: u64,
        nt: usize,
        n_heads: usize,
        head_dim: usize,
        n_nope: usize,
        comp_rope: bool,
        sin_sign: f32,
    ) -> Result<(), String> {
        let freq_base = if comp_rope {
            self.cfg.compress_rope_freq_base
        } else {
            self.cfg.rope_freq_base
        };
        let freq_scale = if comp_rope {
            self.cfg.rope_freq_scale
        } else {
            1.0
        };
        let ext_factor = if comp_rope { 1.0 } else { 0.0 };
        let attn_factor = dsv4_rope_attn_factor(freq_scale, ext_factor);
        let n_ctx_orig = if comp_rope { self.cfg.rope_orig_ctx as i32 } else { 0 };
        let beta_fast = if comp_rope { self.cfg.yarn_beta_fast } else { 0.0 };
        let beta_slow = if comp_rope { self.cfg.yarn_beta_slow } else { 0.0 };

        let mut x = x_dev;
        let mut pos = pos_dev;
        let mut nt_i = nt as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut nn_i = n_nope as i32;
        let mut nr_i = self.cfg.n_rot as i32;
        let mut fb = freq_base;
        let mut fs = freq_scale;
        let mut ef = ext_factor;
        let mut af = attn_factor;
        let mut co = n_ctx_orig;
        let mut bf = beta_fast;
        let mut bs = beta_slow;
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

    fn hc_mixes(
        &self,
        inp_dev: u64,
        fn_w: DevWeight,
        scale_w: DevWeight,
        base_w: DevWeight,
        pre_out: u64,
        post_out: u64,
        comb_out: u64,
        nt: usize,
    ) -> Result<(), String> {
        let hc_dim = self.cfg.hc_mult * self.cfg.n_embd;
        self.rms_norm(inp_dev, 0, self.hc_flat.as_device_ptr(), nt, hc_dim)?;
        self.matmul(fn_w, self.hc_flat.as_device_ptr(), self.hc_mixes.as_device_ptr(), nt, false)?;

        let mut mixes = self.hc_mixes.as_device_ptr();
        let mut scale = self.weight_bufs[scale_w.buf_idx].as_device_ptr();
        let mut base = self.weight_bufs[base_w.buf_idx].as_device_ptr();
        let mut pre = pre_out;
        let mut post = post_out;
        let mut comb = comb_out;
        let mut nt_i = nt as i32;
        let mut iters = self.cfg.hc_sinkhorn_iters as i32;
        let mut eps = self.cfg.hc_eps;
        unsafe {
            self.kernels.hc_mix_sinkhorn.launch(
                (div_ceil(nt, 64), 1, 1),
                (64, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut mixes as *mut _ as *mut c_void,
                    &mut scale as *mut _ as *mut c_void,
                    &mut base as *mut _ as *mut c_void,
                    &mut pre as *mut _ as *mut c_void,
                    &mut post as *mut _ as *mut c_void,
                    &mut comb as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut iters as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn hc_pre(&self, x_dev: u64, pre_dev: u64, out_dev: u64, nt: usize) -> Result<(), String> {
        let mut x = x_dev;
        let mut pre = pre_dev;
        let mut out = out_dev;
        let mut nt_i = nt as i32;
        let mut hc_i = self.cfg.hc_mult as i32;
        let mut d_i = self.cfg.n_embd as i32;
        let total = nt * self.cfg.n_embd;
        unsafe {
            self.kernels.hc_pre.launch(
                (div_ceil(total, 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut pre as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut hc_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn hc_post(
        &self,
        cur_dev: u64,
        res_dev: u64,
        post_dev: u64,
        comb_dev: u64,
        out_dev: u64,
        nt: usize,
    ) -> Result<(), String> {
        let mut cur = cur_dev;
        let mut res = res_dev;
        let mut post = post_dev;
        let mut comb = comb_dev;
        let mut out = out_dev;
        let mut nt_i = nt as i32;
        let mut hc_i = self.cfg.hc_mult as i32;
        let mut d_i = self.cfg.n_embd as i32;
        let total = nt * self.cfg.hc_mult * self.cfg.n_embd;
        unsafe {
            self.kernels.hc_post.launch(
                (div_ceil(total, 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut cur as *mut _ as *mut c_void,
                    &mut res as *mut _ as *mut c_void,
                    &mut post as *mut _ as *mut c_void,
                    &mut comb as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut hc_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    /// Run a contiguous token chunk across `history[start_pos .. start_pos + tokens.len()]`,
    /// returning final-token `vocab_size` F32 logits when `return_logits` is true.
    pub fn forward_chunk(
        &mut self,
        tokens: &[i32],
        history: &[i32],
        start_pos: usize,
        return_logits: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        let nt = tokens.len();
        assert!(nt > 0 && nt <= self.max_chunk);
        assert_eq!(start_pos, self.kv.seq_len);
        assert!(start_pos + nt <= self.max_ctx);

        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let tok_raw = self
            .model
            .tensor_bytes("token_embd.weight")
            .ok_or("missing token_embd.weight")?;
        let tok_rb = GgmlType::Q5_K.nbytes(d).map_err(|e| e.to_string())?;
        for (i, &tid) in tokens.iter().enumerate() {
            let row = &tok_raw[(tid as usize) * tok_rb..((tid as usize) + 1) * tok_rb];
            dequantize_row_q5_k(row, &mut self.host_emb[i * d..(i + 1) * d]);
        }
        self.cur_f32
            .upload_at_async(0, &self.host_emb[..nt * d], &self.stream)?;

        // Hash and gather Engram IQ4_NL rows on Optane fsdax for all PLE layers
        if let Some(engram_tbl) = self.model.tensor_bytes("per_layer_token_embd.weight") {
            let n_cols = self.cfg.ple_n_heads;
            let h_dim = self.cfg.ple_head_dim;
            for ei in 0..self.cfg.ple_layers.len() {
                engram_hash_sequence(
                    &self.cfg,
                    ei,
                    &history[..start_pos + nt],
                    start_pos,
                    &mut self.host_engram_ids[..nt * n_cols],
                );
                gather_engram_rows_f32(
                    engram_tbl,
                    h_dim,
                    &self.host_engram_ids[..nt * n_cols],
                    &mut self.host_engram_rows[..nt * n_cols * h_dim],
                );
                self.engram_rows_dev[ei].upload_at_async(
                    0,
                    &self.host_engram_rows[..nt * n_cols * h_dim],
                    &self.stream,
                )?;
            }
        }

        // Upload positions and per-token n_visible counts
        let pos_vec: Vec<i32> = (0..nt).map(|i| (start_pos + i) as i32).collect();
        let n_vis_r2: Vec<i32> = pos_vec.iter().map(|&p| (p + 1) / 2).collect();
        let n_vis_r1: Vec<i32> = pos_vec.iter().map(|&p| p + 1).collect();
        self.dev_pos.upload_at_async(0, &pos_vec, &self.stream)?;
        self.dev_n_vis_r2.upload_at_async(0, &n_vis_r2, &self.stream)?;
        self.dev_n_vis_r1.upload_at_async(0, &n_vis_r1, &self.stream)?;

        // hc_init: broadcast cur_f32 -> inp_l [nt, hc, d]
        {
            let mut x = self.cur_f32.as_device_ptr();
            let mut out = self.inp_l.as_device_ptr();
            let mut nt_i = nt as i32;
            let mut hc_i = hc as i32;
            let mut d_i = d as i32;
            unsafe {
                self.kernels.hc_init.launch(
                    (div_ceil(nt * hc * d, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut x as *mut _ as *mut c_void,
                        &mut out as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut hc_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }

        let n_nope = DSV41_HEAD_DIM - self.cfg.n_rot;
        let kq_scale = 1.0f32 / (DSV41_HEAD_DIM as f32).sqrt();
        let debug_stats = std::env::var("TI_DSV41_DEBUG_STATS").ok().as_deref() == Some("1");
        let mut cand_n_comp_max = 0usize;

        for il in 0..self.cfg.block_count {
            let lyr = &self.layers[il];

            // 1. Engram injection (layers 1, 14)
            if let Some(ei) = self.cfg.engram_index(il) {
                if let (Some(ekv), Some(egate)) = (lyr.engram_kv, lyr.engram_gate) {
                    self.matmul(
                        ekv,
                        self.engram_rows_dev[ei].as_device_ptr(),
                        self.engram_kv_proj.as_device_ptr(),
                        nt,
                        false,
                    )?;
                    let mut x = self.inp_l.as_device_ptr();
                    let mut kvp = self.engram_kv_proj.as_device_ptr();
                    let mut eg = self.weight_bufs[egate.buf_idx].as_device_ptr();
                    let mut nt_i = nt as i32;
                    let mut hc_i = hc as i32;
                    let mut d_i = d as i32;
                    let mut eps = self.cfg.rms_eps;
                    unsafe {
                        self.kernels.engram_apply.launch(
                            (hc as u32, nt as u32, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut x as *mut _ as *mut c_void,
                                &mut kvp as *mut _ as *mut c_void,
                                &mut eg as *mut _ as *mut c_void,
                                &mut nt_i as *mut _ as *mut c_void,
                                &mut hc_i as *mut _ as *mut c_void,
                                &mut d_i as *mut _ as *mut c_void,
                                &mut eps as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                }
            }

            // 2. Attention mHC mixes & pre
            self.residual
                .copy_from_dev_async(0, self.inp_l.as_device_ptr(), nt * hc * d * 4, &self.stream)?;
            self.hc_mixes(
                self.inp_l.as_device_ptr(),
                lyr.hc_attn_fn,
                lyr.hc_attn_scale,
                lyr.hc_attn_base,
                self.attn_pre.as_device_ptr(),
                self.attn_post.as_device_ptr(),
                self.attn_comb.as_device_ptr(),
                nt,
            )?;

            if il == 0 {
                // Copy stream 0 for each token: strided [nt, hc, d] -> [nt, d]
                for t in 0..nt {
                    self.cur_f32.copy_from_dev_async(
                        t * d * 4,
                        self.inp_l.as_device_ptr() + ((t * hc) * d * 4) as u64,
                        d * 4,
                        &self.stream,
                    )?;
                }
            } else {
                self.hc_pre(
                    self.inp_l.as_device_ptr(),
                    self.pre_prev.as_device_ptr(),
                    self.cur_f32.as_device_ptr(),
                    nt,
                )?;
            }

            // 3. Attention RMSNorm + Q/KV projections
            self.rms_norm(
                self.cur_f32.as_device_ptr(),
                self.weight_bufs[lyr.attn_norm.buf_idx].as_device_ptr(),
                self.cur_f32.as_device_ptr(),
                nt,
                d,
            )?;

            self.matmul(lyr.wq_a, self.cur_f32.as_device_ptr(), self.qr.as_device_ptr(), nt, false)?;
            self.rms_norm(
                self.qr.as_device_ptr(),
                self.weight_bufs[lyr.attn_q_a_norm.buf_idx].as_device_ptr(),
                self.qr.as_device_ptr(),
                nt,
                self.cfg.n_lora_q,
            )?;
            self.matmul(lyr.wq_b, self.qr.as_device_ptr(), self.q.as_device_ptr(), nt, false)?;

            self.matmul(lyr.wkv, self.cur_f32.as_device_ptr(), self.kv_cur.as_device_ptr(), nt, false)?;
            self.rms_norm(
                self.kv_cur.as_device_ptr(),
                self.weight_bufs[lyr.attn_kv_a_norm.buf_idx].as_device_ptr(),
                self.kv_cur.as_device_ptr(),
                nt,
                DSV41_HEAD_DIM,
            )?;

            let ratio = self.cfg.compress_ratios[il] as usize;
            let comp_rope = ratio != 0;
            self.apply_rope(
                self.q.as_device_ptr(),
                self.dev_pos.as_device_ptr(),
                nt,
                self.cfg.n_head,
                DSV41_HEAD_DIM,
                n_nope,
                comp_rope,
                1.0,
            )?;
            self.apply_rope(
                self.kv_cur.as_device_ptr(),
                self.dev_pos.as_device_ptr(),
                nt,
                1,
                DSV41_HEAD_DIM,
                n_nope,
                comp_rope,
                1.0,
            )?;

            // Write raw SWA ring
            {
                let mut kv_p = self.kv_cur.as_device_ptr();
                let mut ring_p = self.kv.raw_rings[il].as_device_ptr();
                let mut pos_p = self.dev_pos.as_device_ptr();
                let mut nt_i = nt as i32;
                let mut hd_i = DSV41_HEAD_DIM as i32;
                let mut rs_i = self.kv.raw_ring_size as i32;
                unsafe {
                    self.kernels.kv_write_raw_f16.launch(
                        (div_ceil(nt * DSV41_HEAD_DIM, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut kv_p as *mut _ as *mut c_void,
                            &mut ring_p as *mut _ as *mut c_void,
                            &mut pos_p as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void,
                            &mut rs_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }

            // 4. CSA / HCA compression + Lightning Indexer
            let mut active_comp_cache: u64 = 0;
            let mut active_topk: u64 = 0;
            let mut active_n_vis: u64 = 0;
            let mut k_sel_layer = 0usize;

            if ratio != 0 {
                let kv_src_il = self.cfg.kv_src[il] as usize;
                let topk_src_il = self.cfg.topk_src[il] as usize;
                let kv_slot = Dsv41KvCache::comp_slot_for_src_layer(kv_src_il)
                    .ok_or("bad kv_src")?;

                // Write compressed rows if kv_src == il
                if kv_src_il == il {
                    let wkv = lyr.attn_comp_wkv.unwrap();
                    let cnorm = lyr.attn_comp_norm.unwrap();
                    let ik_w = lyr.indexer_attn_k.unwrap();
                    let ik_n = lyr.indexer_k_norm.unwrap();

                    self.matmul(wkv, self.cur_f32.as_device_ptr(), self.comp_kv.as_device_ptr(), nt, false)?;

                    let start_blocks = start_pos / ratio;
                    let end_blocks = (start_pos + nt) / ratio;
                    let n_out = end_blocks - start_blocks;

                    if ratio == 2 {
                        let wgate = lyr.attn_comp_wgate.unwrap();
                        self.matmul(wgate, self.cur_f32.as_device_ptr(), self.comp_score.as_device_ptr(), nt, false)?;

                        if n_out > 0 {
                            let mut st_kv = self.kv.state_kv_r2[kv_slot].as_device_ptr();
                            let mut st_sc = self.kv.state_score_r2[kv_slot].as_device_ptr();
                            let mut ch_kv = self.comp_kv.as_device_ptr();
                            let mut ch_sc = self.comp_score.as_device_ptr();
                            let mut cnorm_p = self.weight_bufs[cnorm.buf_idx].as_device_ptr();
                            let mut out_l = self.comp_latent.as_device_ptr();
                            let mut sp_i = start_pos as i32;
                            let mut nt_i = nt as i32;
                            let mut hd_i = DSV41_HEAD_DIM as i32;
                            let mut eps = self.cfg.rms_eps;
                            unsafe {
                                self.kernels.compress_r2_finish.launch(
                                    (n_out as u32, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut st_kv as *mut _ as *mut c_void,
                                        &mut st_sc as *mut _ as *mut c_void,
                                        &mut ch_kv as *mut _ as *mut c_void,
                                        &mut ch_sc as *mut _ as *mut c_void,
                                        &mut cnorm_p as *mut _ as *mut c_void,
                                        &mut out_l as *mut _ as *mut c_void,
                                        &mut sp_i as *mut _ as *mut c_void,
                                        &mut nt_i as *mut _ as *mut c_void,
                                        &mut hd_i as *mut _ as *mut c_void,
                                        &mut eps as *mut _ as *mut c_void,
                                    ],
                                )?;
                            }
                        }

                        // Save trailing odd position (which is even pos index) if any
                        if (start_pos + nt) % 2 == 1 {
                            let off = (nt - 1) * DSV41_HEAD_DIM * 4;
                            self.kv.state_kv_r2[kv_slot].copy_from_dev_async(
                                0,
                                self.comp_kv.as_device_ptr() + off as u64,
                                DSV41_HEAD_DIM * 4,
                                &self.stream,
                            )?;
                            self.kv.state_score_r2[kv_slot].copy_from_dev_async(
                                0,
                                self.comp_score.as_device_ptr() + off as u64,
                                DSV41_HEAD_DIM * 4,
                                &self.stream,
                            )?;
                        }
                    } else {
                        self.rms_norm(
                            self.comp_kv.as_device_ptr(),
                            self.weight_bufs[cnorm.buf_idx].as_device_ptr(),
                            self.comp_latent.as_device_ptr(),
                            n_out,
                            DSV41_HEAD_DIM,
                        )?;
                    }

                    if n_out > 0 {
                        self.matmul(ik_w, self.comp_latent.as_device_ptr(), self.ik_buf.as_device_ptr(), n_out, false)?;
                        self.rms_norm(
                            self.ik_buf.as_device_ptr(),
                            self.weight_bufs[ik_n.buf_idx].as_device_ptr(),
                            self.ik_buf.as_device_ptr(),
                            n_out,
                            DSV41_IDX_DIM,
                        )?;

                        let comp_pos: Vec<i32> = (0..n_out)
                            .map(|b| ((start_blocks + b) * ratio) as i32)
                            .collect();
                        self.dev_comp_pos.upload_at_async(0, &comp_pos, &self.stream)?;
                        self.apply_rope(
                            self.ik_buf.as_device_ptr(),
                            self.dev_comp_pos.as_device_ptr(),
                            n_out,
                            1,
                            DSV41_IDX_DIM,
                            DSV41_IDX_DIM - self.cfg.n_rot,
                            true,
                            1.0,
                        )?;
                        self.apply_rope(
                            self.comp_latent.as_device_ptr(),
                            self.dev_comp_pos.as_device_ptr(),
                            n_out,
                            1,
                            DSV41_HEAD_DIM,
                            n_nope,
                            true,
                            1.0,
                        )?;

                        let mut comp_p = self.comp_latent.as_device_ptr();
                        let mut ik_p = self.ik_buf.as_device_ptr();
                        let mut cc_p = self.kv.comp_caches[kv_slot].as_device_ptr();
                        let mut first_row = start_blocks as i32;
                        let mut n_blk_i = n_out as i32;
                        let mut hd_i = DSV41_HEAD_DIM as i32;
                        let mut id_i = DSV41_IDX_DIM as i32;
                        let mut st_i = DSV41_COMP_STRIDE as i32;
                        unsafe {
                            self.kernels.pack_comp_cache_f16.launch(
                                (div_ceil(n_out * DSV41_COMP_STRIDE, 256), 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut comp_p as *mut _ as *mut c_void,
                                    &mut ik_p as *mut _ as *mut c_void,
                                    &mut cc_p as *mut _ as *mut c_void,
                                    &mut first_row as *mut _ as *mut c_void,
                                    &mut n_blk_i as *mut _ as *mut c_void,
                                    &mut hd_i as *mut _ as *mut c_void,
                                    &mut id_i as *mut _ as *mut c_void,
                                    &mut st_i as *mut _ as *mut c_void,
                                ],
                            )?;
                        }
                    }
                }

                let max_n_comp = (start_pos + nt) / ratio;
                if max_n_comp > 0 {
                    let topk_slot = Self::idx_slot_for_src(topk_src_il as i32);
                    let n_vis_dev = if ratio == 2 {
                        self.dev_n_vis_r2.as_device_ptr()
                    } else {
                        self.dev_n_vis_r1.as_device_ptr()
                    };

                    if topk_src_il == il {
                        let iq_w = lyr.indexer_attn_q_b.unwrap();
                        let iw_w = lyr.indexer_proj.unwrap();
                        self.matmul(iq_w, self.qr.as_device_ptr(), self.iq_buf.as_device_ptr(), nt, false)?;
                        self.apply_rope(
                            self.iq_buf.as_device_ptr(),
                            self.dev_pos.as_device_ptr(),
                            nt,
                            self.cfg.indexer_head_count,
                            DSV41_IDX_DIM,
                            DSV41_IDX_DIM - self.cfg.n_rot,
                            true,
                            1.0,
                        )?;
                        self.matmul(iw_w, self.cur_f32.as_device_ptr(), self.iw_buf.as_device_ptr(), nt, false)?;
                        {
                            let mut ptr = self.iw_buf.as_device_ptr();
                            let mut s = 1.0f32 / ((self.cfg.indexer_head_count * DSV41_IDX_DIM) as f32).sqrt();
                            let mut n_i = (nt * self.cfg.indexer_head_count) as i32;
                            unsafe {
                                self.kernels.scale_inplace.launch(
                                    (div_ceil(nt * self.cfg.indexer_head_count, 256), 1, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut ptr as *mut _ as *mut c_void,
                                        &mut s as *mut _ as *mut c_void,
                                        &mut n_i as *mut _ as *mut c_void,
                                    ],
                                )?;
                            }
                        }

                        let pick_blk = self.cfg.cand_src == il as i32;
                        let use_blk = self.cfg.cand_src >= 0 && (il as i32) > self.cfg.cand_src && cand_n_comp_max > 0;
                        let mut cb_ptr: u64 = if use_blk { self.cand_blocks.as_device_ptr() } else { 0 };
                        let mut n_cb_i: i32 = if use_blk {
                            let n_blk_prev = (cand_n_comp_max + self.cfg.cand_block_size - 1) / self.cfg.cand_block_size;
                            self.cfg.cand_topk_blocks.min(n_blk_prev) as i32
                        } else {
                            0
                        };
                        let mut cbs_i = self.cfg.cand_block_size as i32;

                        {
                            let mut iq_p = self.iq_buf.as_device_ptr();
                            let mut cc_p = self.kv.comp_caches[kv_slot].as_device_ptr();
                            let mut iw_p = self.iw_buf.as_device_ptr();
                            let mut nv_p = n_vis_dev;
                            let mut sc_p = self.idx_scores.as_device_ptr();
                            let mut nt_i = nt as i32;
                            let mut mc_i = max_n_comp as i32;
                            let mut nih_i = self.cfg.indexer_head_count as i32;
                            let mut id_i = DSV41_IDX_DIM as i32;
                            let mut st_i = DSV41_COMP_STRIDE as i32;
                            let mut hd_i = DSV41_HEAD_DIM as i32;
                            unsafe {
                                self.kernels.lightning_indexer_score.launch(
                                    (div_ceil(max_n_comp, 64), nt as u32, 1),
                                    (64, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut iq_p as *mut _ as *mut c_void,
                                        &mut cc_p as *mut _ as *mut c_void,
                                        &mut iw_p as *mut _ as *mut c_void,
                                        &mut nv_p as *mut _ as *mut c_void,
                                        &mut cb_ptr as *mut _ as *mut c_void,
                                        &mut n_cb_i as *mut _ as *mut c_void,
                                        &mut cbs_i as *mut _ as *mut c_void,
                                        &mut sc_p as *mut _ as *mut c_void,
                                        &mut nt_i as *mut _ as *mut c_void,
                                        &mut mc_i as *mut _ as *mut c_void,
                                        &mut nih_i as *mut _ as *mut c_void,
                                        &mut id_i as *mut _ as *mut c_void,
                                        &mut st_i as *mut _ as *mut c_void,
                                        &mut hd_i as *mut _ as *mut c_void,
                                    ],
                                )?;
                            }
                        }

                        if pick_blk {
                            let n_blk_max = (max_n_comp + self.cfg.cand_block_size - 1) / self.cfg.cand_block_size;
                            let n_cand_out = self.cfg.cand_topk_blocks.min(n_blk_max);
                            cand_n_comp_max = max_n_comp;
                            let mut sc_p = self.idx_scores.as_device_ptr();
                            let mut nv_p = n_vis_dev;
                            let mut cb_out = self.cand_blocks.as_device_ptr();
                            let mut nt_i = nt as i32;
                            let mut mc_i = max_n_comp as i32;
                            let mut bs_i = self.cfg.cand_block_size as i32;
                            let mut tkb_i = self.cfg.cand_topk_blocks as i32;
                            let mut nco_i = n_cand_out as i32;
                            unsafe {
                                self.kernels.cand_pool_topk.launch(
                                    (nt as u32, 1, 1),
                                    (256, 1, 1),
                                    (n_blk_max * 4) as u32,
                                    &self.stream,
                                    &mut [
                                        &mut sc_p as *mut _ as *mut c_void,
                                        &mut nv_p as *mut _ as *mut c_void,
                                        &mut cb_out as *mut _ as *mut c_void,
                                        &mut nt_i as *mut _ as *mut c_void,
                                        &mut mc_i as *mut _ as *mut c_void,
                                        &mut bs_i as *mut _ as *mut c_void,
                                        &mut tkb_i as *mut _ as *mut c_void,
                                        &mut nco_i as *mut _ as *mut c_void,
                                    ],
                                )?;
                            }
                        }

                        let k_sel = max_n_comp.min(self.cfg.indexer_top_k);
                        let mut sc_p = self.idx_scores.as_device_ptr();
                        let mut nv_p = n_vis_dev;
                        let mut tk_out = self.topk_idx[topk_slot].as_device_ptr();
                        let mut nt_i = nt as i32;
                        let mut mc_i = max_n_comp as i32;
                        let mut tk_i = k_sel as i32;
                        unsafe {
                            self.kernels.indexer_topk_sort.launch(
                                (nt as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut sc_p as *mut _ as *mut c_void,
                                    &mut nv_p as *mut _ as *mut c_void,
                                    &mut tk_out as *mut _ as *mut c_void,
                                    &mut nt_i as *mut _ as *mut c_void,
                                    &mut mc_i as *mut _ as *mut c_void,
                                    &mut tk_i as *mut _ as *mut c_void,
                                ],
                            )?;
                        }
                    }

                    active_comp_cache = self.kv.comp_caches[kv_slot].as_device_ptr();
                    active_topk = self.topk_idx[topk_slot].as_device_ptr();
                    active_n_vis = n_vis_dev;
                    k_sel_layer = max_n_comp.min(self.cfg.indexer_top_k);
                }
            }

            // 5. Unified Attention + inverse RoPE + wo_a + wo_b
            {
                let mut q_p = self.q.as_device_ptr();
                let mut ring_p = self.kv.raw_rings[il].as_device_ptr();
                let mut cc_p = active_comp_cache;
                let mut tk_p = active_topk;
                let mut nv_p = active_n_vis;
                let mut pos_p = self.dev_pos.as_device_ptr();
                let mut sinks_p = self.weight_bufs[lyr.attn_sinks.buf_idx].as_device_ptr();
                let mut out_p = self.attn_out.as_device_ptr();
                let mut nt_i = nt as i32;
                let mut nh_i = self.cfg.n_head as i32;
                let mut hd_i = DSV41_HEAD_DIM as i32;
                let mut swa_i = self.cfg.sliding_window as i32;
                let mut rrs_i = self.kv.raw_ring_size as i32;
                let mut cs_i = DSV41_COMP_STRIDE as i32;
                let mut ks_i = k_sel_layer as i32;
                let mut kqs = kq_scale;
                unsafe {
                    self.kernels.dsv41_attn_f16.launch(
                        (self.cfg.n_head as u32, nt as u32, 1),
                        (32, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut q_p as *mut _ as *mut c_void,
                            &mut ring_p as *mut _ as *mut c_void,
                            &mut cc_p as *mut _ as *mut c_void,
                            &mut tk_p as *mut _ as *mut c_void,
                            &mut nv_p as *mut _ as *mut c_void,
                            &mut pos_p as *mut _ as *mut c_void,
                            &mut sinks_p as *mut _ as *mut c_void,
                            &mut out_p as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void,
                            &mut swa_i as *mut _ as *mut c_void,
                            &mut rrs_i as *mut _ as *mut c_void,
                            &mut cs_i as *mut _ as *mut c_void,
                            &mut ks_i as *mut _ as *mut c_void,
                            &mut kqs as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }

            // Inverse RoPE (-1.0 sin sign) on attention output
            self.apply_rope(
                self.attn_out.as_device_ptr(),
                self.dev_pos.as_device_ptr(),
                nt,
                self.cfg.n_head,
                DSV41_HEAD_DIM,
                n_nope,
                comp_rope,
                -1.0,
            )?;

            // wo_a: grouped Q5_K [8 groups: 4096 -> 1024]
            if nt <= 16 {
                let mut w_p = self.weight_bufs[lyr.wo_a.buf_idx].as_device_ptr();
                let mut x_p = self.attn_out.as_device_ptr();
                let mut y_p = self.oa.as_device_ptr();
                let mut m_i = nt as i32;
                let mut ng_i = self.cfg.o_group_count as i32;
                let mut og_i = self.cfg.o_lora_rank as i32;
                let mut ig_i = (self.cfg.n_head * DSV41_HEAD_DIM / self.cfg.o_group_count) as i32;
                unsafe {
                    self.kernels.grouped_gemv_q5_k_f32.launch(
                        (div_ceil(self.cfg.o_group_count * self.cfg.o_lora_rank, 4), nt as u32, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut x_p as *mut _ as *mut c_void,
                            &mut y_p as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void,
                            &mut og_i as *mut _ as *mut c_void,
                            &mut ig_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            } else {
                let ng = self.cfg.o_group_count;
                let out_g = self.cfg.o_lora_rank;
                let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
                let mut w_p = self.weight_bufs[lyr.wo_a.buf_idx].as_device_ptr();
                let mut wf_p = self.w_f16_stage.as_device_ptr();
                let mut tot_out = (ng * out_g) as i32;
                let mut in_g_i = in_g as i32;
                let nb = in_g >> 8;
                unsafe {
                    self.kernels.dequant_q5_k_f16.launch(
                        (div_ceil(ng * out_g * nb, 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut wf_p as *mut _ as *mut c_void,
                            &mut tot_out as *mut _ as *mut c_void,
                            &mut in_g_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
                let mut x_p = self.attn_out.as_device_ptr();
                let mut xf_p = self.x_f16_stage.as_device_ptr();
                let mut total_x = (nt * ng * in_g) as i32;
                unsafe {
                    self.kernels.f32_to_f16.launch(
                        (div_ceil(nt * ng * in_g, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut x_p as *mut _ as *mut c_void,
                            &mut xf_p as *mut _ as *mut c_void,
                            &mut total_x as *mut _ as *mut c_void,
                        ],
                    )?;
                }
                self._cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    out_g,
                    nt,
                    in_g,
                    1.0,
                    wf_p,
                    in_g,
                    (out_g * in_g) as i64,
                    xf_p,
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
            }

            self.matmul(lyr.wo_b, self.oa.as_device_ptr(), self.cur_f32.as_device_ptr(), nt, false)?;

            // 6. Attention mHC post + FFN mHC mixes/pre
            self.hc_post(
                self.cur_f32.as_device_ptr(),
                self.residual.as_device_ptr(),
                self.attn_post.as_device_ptr(),
                self.attn_comb.as_device_ptr(),
                self.inp_l.as_device_ptr(),
                nt,
            )?;

            self.residual
                .copy_from_dev_async(0, self.inp_l.as_device_ptr(), nt * hc * d * 4, &self.stream)?;
            self.hc_mixes(
                self.inp_l.as_device_ptr(),
                lyr.hc_ffn_fn,
                lyr.hc_ffn_scale,
                lyr.hc_ffn_base,
                self.pre_prev.as_device_ptr(),
                self.ffn_post.as_device_ptr(),
                self.ffn_comb.as_device_ptr(),
                nt,
            )?;
            self.hc_pre(
                self.inp_l.as_device_ptr(),
                self.attn_pre.as_device_ptr(),
                self.cur_f32.as_device_ptr(),
                nt,
            )?;

            // 7. FFN RMSNorm + Router + Shared Expert (GPU) overlapped with CPU MoE
            self.rms_norm(
                self.cur_f32.as_device_ptr(),
                self.weight_bufs[lyr.ffn_norm.buf_idx].as_device_ptr(),
                self.cur_f32.as_device_ptr(),
                nt,
                d,
            )?;

            // Router logits in exact F32
            self.matmul(
                lyr.ffn_gate_inp,
                self.cur_f32.as_device_ptr(),
                self.moe_logits.as_device_ptr(),
                nt,
                true,
            )?;
            {
                let mut l_p = self.moe_logits.as_device_ptr();
                let mut b_p = self.weight_bufs[lyr.exp_probs_b.buf_idx].as_device_ptr();
                let mut ids_p = self.dev_topk_ids.as_device_ptr();
                let mut w_p = self.dev_topk_weights.as_device_ptr();
                let mut nt_i = nt as i32;
                let mut ne_i = self.cfg.n_expert as i32;
                let mut tk_i = self.cfg.n_expert_used as i32;
                let mut ws = if self.cfg.n_expert_used > 1 {
                    self.cfg.expert_weights_scale
                } else {
                    1.0
                };
                unsafe {
                    self.kernels.moe_route.launch(
                        (nt as u32, 1, 1),
                        (32, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut l_p as *mut _ as *mut c_void,
                            &mut b_p as *mut _ as *mut c_void,
                            &mut ids_p as *mut _ as *mut c_void,
                            &mut w_p as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void,
                            &mut ne_i as *mut _ as *mut c_void,
                            &mut tk_i as *mut _ as *mut c_void,
                            &mut ws as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }

            let ids_len = nt * self.cfg.n_expert_used;
            let cur_len = nt * d;
            unsafe {
                self.dev_topk_ids.download_at_async(
                    0,
                    core::slice::from_raw_parts_mut(self.pin_ids.as_mut_ptr() as *mut u32, ids_len),
                    &self.stream,
                )?;
                self.dev_topk_weights.download_at_async(
                    0,
                    core::slice::from_raw_parts_mut(self.pin_weights.as_mut_ptr() as *mut f32, ids_len),
                    &self.stream,
                )?;
                self.cur_f32.download_at_async(
                    0,
                    core::slice::from_raw_parts_mut(self.pin_cur.as_mut_ptr() as *mut f32, cur_len),
                    &self.stream,
                )?;
            }
            // Wait for router/cur_f32 D2H, then overlap GPU shexp with CPU MoE
            self.stream.synchronize()?;

            self.matmul(lyr.ffn_gate_shexp, self.cur_f32.as_device_ptr(), self.shexp_gate.as_device_ptr(), nt, false)?;
            self.matmul(lyr.ffn_up_shexp, self.cur_f32.as_device_ptr(), self.shexp_up.as_device_ptr(), nt, false)?;
            {
                let n_swi = nt * self.cfg.n_ff_exp;
                let mut g_p = self.shexp_gate.as_device_ptr();
                let mut u_p = self.shexp_up.as_device_ptr();
                let mut n_i = n_swi as i32;
                let mut clamp = self.cfg.swiglu_clamp_shexp[il];
                unsafe {
                    self.kernels.swiglu_clamp.launch(
                        (div_ceil(n_swi, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut g_p as *mut _ as *mut c_void,
                            &mut u_p as *mut _ as *mut c_void,
                            &mut g_p as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut clamp as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            self.matmul(lyr.ffn_down_shexp, self.shexp_gate.as_device_ptr(), self.cur_f32.as_device_ptr(), nt, false)?;

            // Execute CPU MoE concurrently while GPU computes shexp!
            let ids_sl = unsafe { core::slice::from_raw_parts(self.pin_ids.as_ptr() as *const u32, ids_len) };
            let wts_sl = unsafe { core::slice::from_raw_parts(self.pin_weights.as_ptr() as *const f32, ids_len) };
            let cur_sl = unsafe { core::slice::from_raw_parts(self.pin_cur.as_ptr() as *const f32, cur_len) };
            let moe_out_sl = unsafe {
                core::slice::from_raw_parts_mut(self.pin_moe_out.as_mut_ptr() as *mut f32, cur_len)
            };
            self.moe.eval_layer(
                il,
                cur_sl,
                nt,
                ids_sl,
                wts_sl,
                self.cfg.swiglu_clamp_exp[il],
                moe_out_sl,
                self.pool,
            );

            self.dev_moe_out.upload_at_async(0, moe_out_sl, &self.stream)?;
            {
                let mut dst = self.cur_f32.as_device_ptr();
                let mut src = self.dev_moe_out.as_device_ptr();
                let mut n_i = cur_len as i32;
                unsafe {
                    self.kernels.add_inplace.launch(
                        (div_ceil(cur_len, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut dst as *mut _ as *mut c_void,
                            &mut src as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }

            self.hc_post(
                self.cur_f32.as_device_ptr(),
                self.residual.as_device_ptr(),
                self.ffn_post.as_device_ptr(),
                self.ffn_comb.as_device_ptr(),
                self.inp_l.as_device_ptr(),
                nt,
            )?;

            if debug_stats && (il == 0 || il == 1 || il == 2 || il == 14 || il == 20 || il == 39) {
                self.stream.synchronize()?;
                let mut dbg = vec![0.0f32; hc * d];
                self.inp_l
                    .download_at_async(((nt - 1) * hc * d) * 4, &mut dbg, &self.stream)?;
                self.stream.synchronize()?;
                let l2: f64 = dbg.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                eprintln!(
                    "[debug il={il:2}] top_ids={:?} inpL_l2={l2:.4} head={:?}",
                    &ids_sl[(nt - 1) * 6..nt * 6],
                    &dbg[..4]
                );
            }
        }

        self.kv.seq_len += nt;

        if !return_logits {
            self.stream.synchronize()?;
            return Ok(None);
        }

        // Collapse last token with pre_prev[nt - 1], RMSNorm(output_norm), Q5_K lm_head
        let last_inp = self.inp_l.as_device_ptr() + ((nt - 1) * hc * d * 4) as u64;
        let last_pre = self.pre_prev.as_device_ptr() + ((nt - 1) * hc * 4) as u64;
        self.hc_pre(last_inp, last_pre, self.cur_f32.as_device_ptr(), 1)?;
        self.rms_norm(
            self.cur_f32.as_device_ptr(),
            self.weight_bufs[self.output_norm.buf_idx].as_device_ptr(),
            self.cur_f32.as_device_ptr(),
            1,
            d,
        )?;
        self.matmul(
            self.output_weight,
            self.cur_f32.as_device_ptr(),
            self.dev_logits.as_device_ptr(),
            1,
            true,
        )?;
        self.dev_logits
            .download_at_async(0, &mut self.host_logits, &self.stream)?;
        self.stream.synchronize()?;
        Ok(Some(self.host_logits.clone()))
    }

    pub fn forward(&mut self, tokens: &[i32]) -> Result<Vec<f32>, String> {
        let mut history = Vec::with_capacity(self.kv.seq_len + tokens.len());
        history.resize(self.kv.seq_len, 0);
        // Caller should use forward_with_history for multi-step Engram accuracy across chunks,
        // or pass the entire token history slice when prefilling from 0.
        history.extend_from_slice(tokens);
        self.forward_with_history(tokens, &history)
    }

    pub fn forward_with_history(&mut self, tokens: &[i32], full_history: &[i32]) -> Result<Vec<f32>, String> {
        assert_eq!(full_history.len(), self.kv.seq_len + tokens.len());
        let mut off = 0usize;
        let mut out_logits = None;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(self.max_chunk);
            let is_last = off + take == tokens.len();
            let pos0 = self.kv.seq_len;
            out_logits = self.forward_chunk(
                &tokens[off..off + take],
                full_history,
                pos0,
                is_last,
            )?;
            off += take;
        }
        out_logits.ok_or_else(|| "empty token slice".to_string())
    }
}
