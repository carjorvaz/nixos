use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

use ti_cuda::{
    CudaBuffer, CudaContext, CudaEvent, CudaMappedPinnedBuffer, CudaPinnedBuffer, CudaStream,
};
use ti_format::gguf::GgmlType;

use crate::config::Qwen4Config;
use crate::dflash2::{
    Dflash2Config, Dflash2DraftVocab, Dflash2Dtype, Dflash2GpuLayout, Dflash2Pack,
    Dflash2RingCheckpoint, Dflash2RingLog, Dflash2TensorRef, Dflash2VocabMap, DFLASH2_BLOCK_ROWS,
    DFLASH2_CTX_VOCAB_EXTRA, DFLASH2_DEFAULT_STASH_BYTES, DFLASH2_MAX_DRAFTS, DFLASH2_RING_SLOTS,
};
use crate::mtp::MtpDraftResult;
use crate::runtime::cuda_graphs::{DecodeGraphKey, PHASE_DFLASH2_DRAFT};
use crate::runtime::{
    ty_to_embed_code, ty_uses_f32_act, DevWeight, Kernels, Qwen4Runtime, ARGMAX_PARTS,
    DECODE_BATCH_MAX, DFLASH2_TAP_LAYERS, PREFILL_GPU_STATIC_MAX, Q8_1_BLOCK_BYTES,
};

pub const DFLASH2_INGEST_BATCH: usize = 256;
pub const DFLASH2_MAX_CHECKPOINTS: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Dflash2StepParams {
    pub tok_ids: [i32; 8],
    pub start_pos: i32,
    pub c_lo: i32,
    pub c_len: i32,
    pub anchor_tok: i32,
    pub pad: [i32; 4],
}

#[derive(Clone, Debug)]
pub struct PendingSpecTaps {
    pub slot_id: usize,
    pub start_pos: usize,
    pub tokens: Vec<i32>,
    pub row_off: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct PendingTapLogRow {
    pub slot_id: usize,
    pub pos: i64,
    pub tok: i32,
    pub wrote_ring: bool,
}

pub struct Dflash2ShortlistCodebooks {
    pub short_pred_cb: CudaBuffer,
    pub short_succ_cb: CudaBuffer,
    pub host_pred_cb: CudaMappedPinnedBuffer,
    pub host_succ_cb: CudaMappedPinnedBuffer,
    pub tok_to_short: CudaBuffer,
}

impl Dflash2ShortlistCodebooks {
    pub fn vram_bytes(&self) -> usize {
        self.short_pred_cb.bytes() + self.short_succ_cb.bytes() + self.tok_to_short.bytes()
    }
}

pub struct Dflash2SlotRing {
    pub ring_k: CudaBuffer,
    pub ring_v: CudaBuffer,
}

impl Dflash2SlotRing {
    pub fn vram_bytes(&self) -> usize {
        self.ring_k.bytes() + self.ring_v.bytes()
    }
}

pub struct Dflash2GpuState {
    pub cfg: Dflash2Config,
    pub layout: Dflash2GpuLayout,
    pub blob: CudaBuffer,
    pub short_sel: Option<Dflash2ShortlistCodebooks>,
    pub slot_rings: Vec<Option<Dflash2SlotRing>>,
    pub ring_k_ptrs: Vec<CudaBuffer>,
    pub ring_v_ptrs: Vec<CudaBuffer>,
    pub max_slots: usize,
    pub draft_vocab_ids: Option<CudaBuffer>,
    pub draft_vocab_len: usize,
    pub vocab_map: Option<Dflash2VocabMap>,
    pub stream_tap: CudaStream,
    pub ev_tap_ready: CudaEvent,
    pub ev_tap_done: CudaEvent,
    pub fc_accum_f32: CudaBuffer,
    pub fc_accum_cap: usize,
    pub ingest_cap: usize,
    pub step_params: CudaBuffer,
    pub h_buf: CudaBuffer,
    pub xn_f32: CudaBuffer,
    pub xn_q8: CudaBuffer,
    pub x_conv_f32: CudaBuffer,
    pub x_conv_q8: CudaBuffer,
    pub conv_dyn: CudaBuffer,
    pub q_buf: CudaBuffer,
    pub k_buf: CudaBuffer,
    pub v_buf: CudaBuffer,
    pub attn_out: CudaBuffer,
    pub attn_q8: CudaBuffer,
    pub o_proj_buf: CudaBuffer,
    pub mlp_g: CudaBuffer,
    pub mlp_u: CudaBuffer,
    pub mlp_mid_q8: CudaBuffer,
    pub mlp_dn: CudaBuffer,
    pub final_h_f32: CudaBuffer,
    pub final_h_q8: CudaBuffer,
    pub sel_hp: CudaBuffer,
    pub draft_logits: Option<CudaBuffer>,
    pub topk_part_ids: CudaBuffer,
    pub topk_part_vals: CudaBuffer,
    pub topk_ids: CudaBuffer,
    pub topk_vals: CudaBuffer,
    pub out_path: CudaBuffer,
    pub out_top1: CudaBuffer,
    pub out_probs: CudaBuffer,
    pub taps_q8_tmp: CudaBuffer,
    pub log_q_dev: CudaBuffer,
    pub log_d_dev: CudaBuffer,
    pub rebuild_pos_dev: CudaBuffer,
    pub h_log_q: Vec<i8>,
    pub h_log_d: Vec<f32>,
    pub h_tap_log_q: CudaPinnedBuffer,
    pub h_tap_log_d: CudaPinnedBuffer,
    pub pending_log_drain: Vec<PendingTapLogRow>,
    pub tap_inflight: bool,
    pub ring_logs: Vec<Dflash2RingLog>,
    pub ring_checkpoints: BTreeMap<u64, Dflash2RingCheckpoint>,
    pub ring_owner_slot: Option<usize>,
    pub pending_spec_taps: Vec<Option<PendingSpecTaps>>,
    pub draft_calls: u64,
    pub draft_us: u64,
    pub ingest_us: u64,
    pub graph_hits: u64,
}

fn repack_q4_0_to_soa(raw: &[u8]) -> Result<Vec<u8>, String> {
    if raw.len() % 18 != 0 {
        return Err(format!("dflash2: Q4_0 raw len {} not divisible by 18", raw.len()));
    }
    let n_blks = raw.len() / 18;
    let mut out = vec![0u8; raw.len()];
    let (qs_all, d_all) = out.split_at_mut(n_blks * 16);
    for b in 0..n_blks {
        let src = &raw[b * 18..(b + 1) * 18];
        d_all[b * 2..b * 2 + 2].copy_from_slice(&src[0..2]);
        qs_all[b * 16..(b + 1) * 16].copy_from_slice(&src[2..18]);
    }
    Ok(out)
}

fn repack_q8_0_to_soa(raw: &[u8]) -> Result<Vec<u8>, String> {
    if raw.len() % 34 != 0 {
        return Err(format!("dflash2: Q8_0 raw len {} not divisible by 34", raw.len()));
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

#[inline]
pub fn dflash2_cb_dtype_code(dt: Dflash2Dtype) -> i32 {
    match dt {
        Dflash2Dtype::F32 => 0,
        Dflash2Dtype::Bf16 => 1,
        Dflash2Dtype::Q8_0 => 2,
        Dflash2Dtype::Q4_0 => 3,
    }
}

impl Dflash2GpuState {
    pub fn from_pack(
        ctx: &CudaContext,
        pack: &Dflash2Pack,
        draft_vocab: Option<&Dflash2DraftVocab>,
        max_slots: usize,
        max_ctx: usize,
        stream: &CudaStream,
    ) -> Result<Self, String> {
        let cfg = pack.cfg().clone();
        cfg.validate()?;
        if cfg.head_dim > 128 {
            return Err(format!("dflash2: head_dim={} > 128 unsupported", cfg.head_dim));
        }
        if cfg.top_k > 32 {
            return Err(format!("dflash2: top_k={} > 32 unsupported", cfg.top_k));
        }
        if cfg.rank > 512 {
            return Err(format!("dflash2: rank={} > 512 unsupported", cfg.rank));
        }
        let mut layout = pack.layout().clone();

        let mut host_blob = pack.blob.clone();
        for t in &pack.header.tensors {
            if !t.tiled_on_gpu {
                continue;
            }
            let off = t.offset as usize;
            let end = off + t.bytes;
            let repacked = match t.dtype {
                Dflash2Dtype::Q4_0 => repack_q4_0_to_soa(&host_blob[off..end])?,
                Dflash2Dtype::Q8_0 => repack_q8_0_to_soa(&host_blob[off..end])?,
                _ => continue,
            };
            host_blob[off..end].copy_from_slice(&repacked);
        }

        let (blob, short_sel) = if let Some(dv) = draft_vocab.filter(|dv| {
            !dv.ids.is_empty()
                && layout.sel_pred_cb.bytes.saturating_add(layout.sel_succ_cb.bytes) > 4 * 1024 * 1024
        }) {
            let row_bytes = layout.sel_pred_cb.dtype.row_bytes(cfg.rank)?;
            let pred_off = layout.sel_pred_cb.offset as usize;
            let succ_off = layout.sel_succ_cb.offset as usize;
            let pred_raw = &host_blob[pred_off..pred_off + layout.sel_pred_cb.bytes];
            let succ_raw = &host_blob[succ_off..succ_off + layout.sel_succ_cb.bytes];
            let mut host_pred_cb = ctx.alloc_mapped_pinned_bytes(pred_raw.len())?;
            let mut host_succ_cb = ctx.alloc_mapped_pinned_bytes(succ_raw.len())?;
            host_pred_cb.as_mut_slice().copy_from_slice(pred_raw);
            host_succ_cb.as_mut_slice().copy_from_slice(succ_raw);

            let base_len = dv.ids.len();
            let mut tok_to_short_host = vec![-1i32; cfg.vocab];
            let mut short_pred_host = vec![0u8; base_len * row_bytes];
            let mut short_succ_host = vec![0u8; base_len * row_bytes];
            for (si, &tok) in dv.ids.iter().enumerate() {
                if tok >= 0 && (tok as usize) < cfg.vocab {
                    let u = tok as usize;
                    tok_to_short_host[u] = si as i32;
                    let src0 = u * row_bytes;
                    let dst0 = si * row_bytes;
                    short_pred_host[dst0..dst0 + row_bytes]
                        .copy_from_slice(&pred_raw[src0..src0 + row_bytes]);
                    short_succ_host[dst0..dst0 + row_bytes]
                        .copy_from_slice(&succ_raw[src0..src0 + row_bytes]);
                }
            }
            let short_pred_cb = ctx.alloc_bytes(short_pred_host.len().max(256))?;
            let short_succ_cb = ctx.alloc_bytes(short_succ_host.len().max(256))?;
            let tok_to_short = ctx.alloc_bytes(cfg.vocab * 4)?;
            short_pred_cb.upload_async(&short_pred_host, stream)?;
            short_succ_cb.upload_async(&short_succ_host, stream)?;
            tok_to_short.upload_async(&tok_to_short_host, stream)?;

            let mut compact = Vec::<u8>::with_capacity(
                host_blob
                    .len()
                    .saturating_sub(layout.sel_pred_cb.bytes + layout.sel_succ_cb.bytes)
                    + 4096,
            );
            let mut push_ref = |r: &mut Dflash2TensorRef| {
                let pad = (256 - (compact.len() & 255)) & 255;
                compact.resize(compact.len() + pad, 0);
                let new_off = compact.len() as u64;
                let old_off = r.offset as usize;
                compact.extend_from_slice(&host_blob[old_off..old_off + r.bytes]);
                r.offset = new_off;
            };
            push_ref(&mut layout.fc);
            push_ref(&mut layout.hidden_norm);
            push_ref(&mut layout.norm);
            push_ref(&mut layout.sel_hidden_proj);
            for lyr in &mut layout.layers {
                push_ref(&mut lyr.q_proj);
                push_ref(&mut lyr.k_proj);
                push_ref(&mut lyr.v_proj);
                push_ref(&mut lyr.o_proj);
                push_ref(&mut lyr.q_norm);
                push_ref(&mut lyr.k_norm);
                push_ref(&mut lyr.gate_proj);
                push_ref(&mut lyr.up_proj);
                push_ref(&mut lyr.down_proj);
                push_ref(&mut lyr.attn_conv_proj);
                push_ref(&mut lyr.attn_conv_base);
                push_ref(&mut lyr.mlp_conv_proj);
                push_ref(&mut lyr.mlp_conv_base);
                push_ref(&mut lyr.input_ln);
                push_ref(&mut lyr.post_attn_ln);
            }
            layout.sel_pred_cb.offset = 0;
            layout.sel_succ_cb.offset = 0;
            layout.blob_bytes = compact.len() as u64;
            let blob = ctx.alloc_bytes(compact.len().max(256))?;
            blob.upload_async(&compact, stream)?;
            (
                blob,
                Some(Dflash2ShortlistCodebooks {
                    short_pred_cb,
                    short_succ_cb,
                    host_pred_cb,
                    host_succ_cb,
                    tok_to_short,
                }),
            )
        } else {
            let blob = ctx.alloc_bytes(host_blob.len().max(256))?;
            blob.upload_async(&host_blob, stream)?;
            (blob, None)
        };

        let n = cfg.hidden;
        let nh = cfg.heads;
        let nkv = cfg.kv_heads;
        let hd = cfg.head_dim;
        let inter = cfg.inter;
        let rank = cfg.rank;
        let top_k = cfg.top_k;
        let b_max = DFLASH2_BLOCK_ROWS;
        let d_max = DFLASH2_MAX_DRAFTS;
        let ingest_cap = DFLASH2_INGEST_BATCH.max(b_max);
        let fc_accum_cap = PREFILL_GPU_STATIC_MAX.min(max_ctx.max(b_max));

        let max_slots = max_slots.max(1);
        let ring_layer_bytes = DFLASH2_RING_SLOTS * nkv * hd * 2;
        let ring_total_bytes = cfg.layers * ring_layer_bytes;
        let ring0_k = ctx.alloc_bytes(ring_total_bytes)?;
        let ring0_v = ctx.alloc_bytes(ring_total_bytes)?;
        ring0_k.memset_zero_async(0, ring_total_bytes, stream)?;
        ring0_v.memset_zero_async(0, ring_total_bytes, stream)?;
        let mut ring_k_ptrs = Vec::with_capacity(cfg.layers);
        let mut ring_v_ptrs = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let rk_buf = ctx.alloc_bytes(max_slots * 8)?;
            let rv_buf = ctx.alloc_bytes(max_slots * 8)?;
            let k_p = ring0_k.as_device_ptr() + (l * ring_layer_bytes) as u64;
            let v_p = ring0_v.as_device_ptr() + (l * ring_layer_bytes) as u64;
            let init_k = vec![k_p; max_slots];
            let init_v = vec![v_p; max_slots];
            rk_buf.upload_async(&init_k, stream)?;
            rv_buf.upload_async(&init_v, stream)?;
            ring_k_ptrs.push(rk_buf);
            ring_v_ptrs.push(rv_buf);
        }
        let mut slot_rings: Vec<Option<Dflash2SlotRing>> = Vec::with_capacity(max_slots);
        slot_rings.push(Some(Dflash2SlotRing {
            ring_k: ring0_k,
            ring_v: ring0_v,
        }));
        for _ in 1..max_slots {
            slot_rings.push(None);
        }

        let (draft_vocab_ids, draft_vocab_len, draft_logits, vocab_map) =
            if let Some(dv) = draft_vocab {
                if dv.ids.is_empty() {
                    (None, 0, None, None)
                } else {
                    let mut vmap =
                        Dflash2VocabMap::new(&dv.ids, cfg.vocab, DFLASH2_CTX_VOCAB_EXTRA);
                    let total_cap = vmap.total_cap();
                    let ids_buf = ctx.alloc_bytes(total_cap * 4)?;
                    ids_buf.upload_async(vmap.ids(), stream)?;
                    let _ = vmap.take_dirty_range();
                    let lg_buf = ctx.alloc_bytes(d_max * total_cap * 4)?;
                    (Some(ids_buf), total_cap, Some(lg_buf), Some(vmap))
                }
            } else {
                (None, 0, None, None)
            };
        let stream_tap = ctx.new_stream()?;
        let ev_tap_ready = ctx.new_event()?;
        let ev_tap_done = ctx.new_event()?;

        let fc_accum_f32 = ctx.alloc_bytes(fc_accum_cap * n * 4)?;
        let step_params = ctx.alloc_bytes(core::mem::size_of::<Dflash2StepParams>())?;
        let h_buf = ctx.alloc_bytes(ingest_cap * n * 4)?;
        let xn_f32 = ctx.alloc_bytes(ingest_cap * n * 4)?;
        let xn_q8 = ctx.alloc_bytes(ingest_cap * (n / 32) * Q8_1_BLOCK_BYTES)?;
        let x_conv_f32 = ctx.alloc_bytes(b_max * n * 4)?;
        let x_conv_q8 = ctx.alloc_bytes(b_max * (n / 32) * Q8_1_BLOCK_BYTES)?;
        let conv_dyn = ctx.alloc_bytes(b_max * cfg.conv_proj_rows() * 4)?;
        let q_buf = ctx.alloc_bytes(b_max * nh * hd * 4)?;
        let k_buf = ctx.alloc_bytes(ingest_cap * nkv * hd * 4)?;
        let v_buf = ctx.alloc_bytes(ingest_cap * nkv * hd * 4)?;
        let attn_out = ctx.alloc_bytes(b_max * nh * hd * 4)?;
        let attn_q8 = ctx.alloc_bytes(b_max * ((nh * hd) / 32) * Q8_1_BLOCK_BYTES)?;
        let o_proj_buf = ctx.alloc_bytes(b_max * n * 4)?;
        let mlp_g = ctx.alloc_bytes(b_max * inter * 4)?;
        let mlp_u = ctx.alloc_bytes(b_max * inter * 4)?;
        let mlp_mid_q8 = ctx.alloc_bytes(b_max * (inter / 32) * Q8_1_BLOCK_BYTES)?;
        let mlp_dn = ctx.alloc_bytes(b_max * n * 4)?;
        let final_h_f32 = ctx.alloc_bytes(b_max * n * 4)?;
        let final_h_q8 = ctx.alloc_bytes(b_max * (n / 32) * Q8_1_BLOCK_BYTES)?;
        let sel_hp = ctx.alloc_bytes(d_max * rank * 4)?;
        let topk_part_ids = ctx.alloc_bytes(d_max * ARGMAX_PARTS * top_k * 4)?;
        let topk_part_vals = ctx.alloc_bytes(d_max * ARGMAX_PARTS * top_k * 4)?;
        let topk_ids = ctx.alloc_bytes(d_max * top_k * 4)?;
        let topk_vals = ctx.alloc_bytes(d_max * top_k * 4)?;
        let out_path = ctx.alloc_bytes(d_max * 4)?;
        let out_top1 = ctx.alloc_bytes(d_max * 4)?;
        let out_probs = ctx.alloc_bytes(d_max * 4)?;
        let taps_q8_tmp = ctx.alloc_bytes(b_max * (cfg.tap_dim() / 32) * Q8_1_BLOCK_BYTES)?;
        let log_q_dev = ctx.alloc_bytes(ingest_cap * n)?;
        let log_d_dev = ctx.alloc_bytes(ingest_cap * (n / 32) * 4)?;
        let rebuild_pos_dev = ctx.alloc_bytes(ingest_cap * 4)?;
        let h_tap_log_q = ctx.alloc_pinned_bytes(DECODE_BATCH_MAX * n)?;
        let h_tap_log_d = ctx.alloc_pinned_bytes(DECODE_BATCH_MAX * (n / 32) * 4)?;

        let ring_logs = (0..max_slots.max(1))
            .map(|_| Dflash2RingLog::new(n, cfg.window, DFLASH2_DEFAULT_STASH_BYTES))
            .collect();

        stream.synchronize()?;

        Ok(Self {
            cfg,
            layout,
            blob,
            short_sel,
            slot_rings,
            ring_k_ptrs,
            ring_v_ptrs,
            max_slots,
            draft_vocab_ids,
            draft_vocab_len,
            vocab_map,
            stream_tap,
            ev_tap_ready,
            ev_tap_done,
            fc_accum_f32,
            fc_accum_cap,
            ingest_cap,
            step_params,
            h_buf,
            xn_f32,
            xn_q8,
            x_conv_f32,
            x_conv_q8,
            conv_dyn,
            q_buf,
            k_buf,
            v_buf,
            attn_out,
            attn_q8,
            o_proj_buf,
            mlp_g,
            mlp_u,
            mlp_mid_q8,
            mlp_dn,
            final_h_f32,
            final_h_q8,
            sel_hp,
            draft_logits,
            topk_part_ids,
            topk_part_vals,
            topk_ids,
            topk_vals,
            out_path,
            out_top1,
            out_probs,
            taps_q8_tmp,
            log_q_dev,
            log_d_dev,
            rebuild_pos_dev,
            h_log_q: vec![0i8; ingest_cap * n],
            h_log_d: vec![0.0f32; ingest_cap * (n / 32)],
            h_tap_log_q,
            h_tap_log_d,
            pending_log_drain: Vec::with_capacity(DECODE_BATCH_MAX),
            tap_inflight: false,
            ring_logs,
            ring_checkpoints: BTreeMap::new(),
            ring_owner_slot: None,
            pending_spec_taps: vec![None; max_slots.max(1)],
            draft_calls: 0,
            draft_us: 0,
            ingest_us: 0,
            graph_hits: 0,
        })
    }

    pub fn load_from_path(
        ctx: &CudaContext,
        pack_path: &Path,
        target_cfg: &Qwen4Config,
        max_slots: usize,
        max_ctx: usize,
        stream: &CudaStream,
    ) -> Result<Self, String> {
        let pack = Dflash2Pack::load_file(pack_path)?;
        let df_cfg = pack.cfg();
        if df_cfg.hidden != target_cfg.n_embd {
            return Err(format!(
                "dflash2: pack hidden={} != model n_embd={}",
                df_cfg.hidden, target_cfg.n_embd
            ));
        }
        if df_cfg.vocab != target_cfg.vocab_size {
            return Err(format!(
                "dflash2: pack vocab={} != model vocab_size={}",
                df_cfg.vocab, target_cfg.vocab_size
            ));
        }
        if df_cfg.taps.len() != DFLASH2_TAP_LAYERS.len() {
            return Err(format!(
                "dflash2: pack taps len {} != {}",
                df_cfg.taps.len(),
                DFLASH2_TAP_LAYERS.len()
            ));
        }
        for &tl in &df_cfg.taps {
            if tl >= target_cfg.n_layer {
                return Err(format!(
                    "dflash2: pack tap layer {tl} >= model n_layer={}",
                    target_cfg.n_layer
                ));
            }
        }
        let discovered = Dflash2DraftVocab::discover_for_pack(pack_path, df_cfg.vocab)?;
        let dv_ref = discovered.as_ref().map(|(_, v)| v);
        Self::from_pack(ctx, &pack, dv_ref, max_slots, max_ctx, stream)
    }

    #[inline]
    pub fn tensor_ptr(&self, r: Dflash2TensorRef) -> u64 {
        self.blob.as_device_ptr() + r.offset
    }

    #[inline]
    pub fn ring_layer_bytes(&self) -> usize {
        DFLASH2_RING_SLOTS * self.cfg.kv_heads * self.cfg.head_dim * 2
    }

    #[inline]
    pub fn ring_total_bytes(&self) -> usize {
        self.cfg.layers * self.ring_layer_bytes()
    }

    #[inline]
    pub fn has_dedicated_ring(&self, slot_id: usize) -> bool {
        self.slot_rings.get(slot_id).is_some_and(Option::is_some)
    }

    pub fn sync_ring_ptrs(&self, stream: &CudaStream) -> Result<(), String> {
        let rlb = self.ring_layer_bytes();
        let n_slots = self.max_slots;
        let r0 = self.slot_rings[0]
            .as_ref()
            .ok_or_else(|| "dflash2: missing slot 0 ring".to_string())?;
        let mut pk = vec![0u64; n_slots];
        let mut pv = vec![0u64; n_slots];
        for l in 0..self.cfg.layers {
            let off = (l * rlb) as u64;
            for s in 0..n_slots {
                let ring = self
                    .slot_rings
                    .get(s)
                    .and_then(|o| o.as_ref())
                    .unwrap_or(r0);
                pk[s] = ring.ring_k.as_device_ptr() + off;
                pv[s] = ring.ring_v.as_device_ptr() + off;
            }
            self.ring_k_ptrs[l].upload_async(&pk, stream)?;
            self.ring_v_ptrs[l].upload_async(&pv, stream)?;
        }
        Ok(())
    }

    pub fn ensure_slot_ring(
        &mut self,
        ctx: &CudaContext,
        slot_id: usize,
        stream: &CudaStream,
    ) -> bool {
        self.ensure_slot_ring_inner(ctx, slot_id, Some(stream))
    }

    pub fn ensure_slot_ring_on_tap(&mut self, ctx: &CudaContext, slot_id: usize) -> bool {
        self.ensure_slot_ring_inner(ctx, slot_id, None)
    }

    fn ensure_slot_ring_inner(
        &mut self,
        ctx: &CudaContext,
        slot_id: usize,
        stream_opt: Option<&CudaStream>,
    ) -> bool {
        if slot_id == 0 || self.has_dedicated_ring(slot_id) {
            return true;
        }
        if slot_id >= self.max_slots {
            return false;
        }
        let ring_bytes = self.ring_total_bytes();
        let need_total = ring_bytes.saturating_mul(2);
        let Ok((free_bytes, _)) = ctx.mem_info() else {
            return false;
        };
        if free_bytes < need_total.saturating_add(128 * 1024 * 1024) {
            return false;
        }
        let Ok(ring_k) = ctx.alloc_bytes(ring_bytes) else {
            return false;
        };
        let Ok(ring_v) = ctx.alloc_bytes(ring_bytes) else {
            return false;
        };
        let st = stream_opt.unwrap_or(&self.stream_tap);
        if ring_k.memset_zero_async(0, ring_bytes, st).is_err()
            || ring_v.memset_zero_async(0, ring_bytes, st).is_err()
        {
            return false;
        }
        self.slot_rings[slot_id] = Some(Dflash2SlotRing { ring_k, ring_v });
        let sync_res = match stream_opt {
            Some(s) => self.sync_ring_ptrs(s),
            None => {
                let rlb = self.ring_layer_bytes();
                let n_slots = self.max_slots;
                let r0 = match self.slot_rings[0].as_ref() {
                    Some(r) => r,
                    None => {
                        self.slot_rings[slot_id] = None;
                        return false;
                    }
                };
                let mut pk = vec![0u64; n_slots];
                let mut pv = vec![0u64; n_slots];
                let mut ok = Ok(());
                for l in 0..self.cfg.layers {
                    let off = (l * rlb) as u64;
                    for s in 0..n_slots {
                        let ring = self
                            .slot_rings
                            .get(s)
                            .and_then(|o| o.as_ref())
                            .unwrap_or(r0);
                        pk[s] = ring.ring_k.as_device_ptr() + off;
                        pv[s] = ring.ring_v.as_device_ptr() + off;
                    }
                    if let Err(e) = self.ring_k_ptrs[l].upload_async(&pk, &self.stream_tap) {
                        ok = Err(e);
                        break;
                    }
                    if let Err(e) = self.ring_v_ptrs[l].upload_async(&pv, &self.stream_tap) {
                        ok = Err(e);
                        break;
                    }
                }
                ok
            }
        };
        if sync_res.is_err() {
            self.slot_rings[slot_id] = None;
            return false;
        }
        if slot_id < self.ring_logs.len() {
            self.ring_logs[slot_id].invalidate_ring();
        }
        true
    }

    pub fn release_slot_ring(&mut self, slot_id: usize, stream: &CudaStream) {
        let _ = self.drain_pending_tap_log();
        if slot_id == 0 || slot_id >= self.slot_rings.len() {
            return;
        }
        if self.slot_rings[slot_id].is_some() {
            let _ = stream.synchronize();
            self.slot_rings[slot_id] = None;
            let _ = self.sync_ring_ptrs(stream);
        }
    }

    #[inline]
    pub fn ring_k_layer_for_slot(&self, slot_id: usize, l: usize) -> u64 {
        let ring = self
            .slot_rings
            .get(slot_id)
            .and_then(|o| o.as_ref())
            .or_else(|| self.slot_rings[0].as_ref())
            .expect("dflash2 slot 0 ring");
        ring.ring_k.as_device_ptr() + (l * self.ring_layer_bytes()) as u64
    }

    #[inline]
    pub fn ring_v_layer_for_slot(&self, slot_id: usize, l: usize) -> u64 {
        let ring = self
            .slot_rings
            .get(slot_id)
            .and_then(|o| o.as_ref())
            .or_else(|| self.slot_rings[0].as_ref())
            .expect("dflash2 slot 0 ring");
        ring.ring_v.as_device_ptr() + (l * self.ring_layer_bytes()) as u64
    }

    #[inline]
    pub fn ring_k_layer(&self, l: usize) -> u64 {
        self.ring_k_layer_for_slot(0, l)
    }

    #[inline]
    pub fn ring_v_layer(&self, l: usize) -> u64 {
        self.ring_v_layer_for_slot(0, l)
    }

    pub fn vram_bytes(&self) -> usize {
        let rings_bytes: usize = self
            .slot_rings
            .iter()
            .filter_map(|o| o.as_ref())
            .map(Dflash2SlotRing::vram_bytes)
            .sum();
        let ptr_tbl_bytes: usize = self
            .ring_k_ptrs
            .iter()
            .chain(self.ring_v_ptrs.iter())
            .map(CudaBuffer::bytes)
            .sum();
        self.blob.bytes()
            + self
                .short_sel
                .as_ref()
                .map_or(0, Dflash2ShortlistCodebooks::vram_bytes)
            + rings_bytes
            + ptr_tbl_bytes
            + self.draft_vocab_ids.as_ref().map_or(0, CudaBuffer::bytes)
            + self.draft_logits.as_ref().map_or(0, CudaBuffer::bytes)
            + self.fc_accum_f32.bytes()
            + self.step_params.bytes()
            + self.h_buf.bytes()
            + self.xn_f32.bytes()
            + self.xn_q8.bytes()
            + self.x_conv_f32.bytes()
            + self.x_conv_q8.bytes()
            + self.conv_dyn.bytes()
            + self.q_buf.bytes()
            + self.k_buf.bytes()
            + self.v_buf.bytes()
            + self.attn_out.bytes()
            + self.attn_q8.bytes()
            + self.o_proj_buf.bytes()
            + self.mlp_g.bytes()
            + self.mlp_u.bytes()
            + self.mlp_mid_q8.bytes()
            + self.mlp_dn.bytes()
            + self.final_h_f32.bytes()
            + self.final_h_q8.bytes()
            + self.sel_hp.bytes()
            + self.topk_part_ids.bytes()
            + self.topk_part_vals.bytes()
            + self.topk_ids.bytes()
            + self.topk_vals.bytes()
            + self.out_path.bytes()
            + self.out_top1.bytes()
            + self.out_probs.bytes()
            + self.taps_q8_tmp.bytes()
            + self.log_q_dev.bytes()
            + self.log_d_dev.bytes()
            + self.rebuild_pos_dev.bytes()
    }

    pub fn drain_pending_tap_log(&mut self) -> Result<(), String> {
        if !self.tap_inflight && self.pending_log_drain.is_empty() {
            return Ok(());
        }
        if self.tap_inflight {
            self.ev_tap_done.synchronize()?;
            self.tap_inflight = false;
        }
        if self.pending_log_drain.is_empty() {
            return Ok(());
        }
        let d = self.cfg.hidden;
        let nb = d / 32;
        let n_rows = self.pending_log_drain.len();
        let q_bytes = self.h_tap_log_q.as_slice();
        let d_bytes = self.h_tap_log_d.as_slice();
        // SAFETY: h_tap_log_q and h_tap_log_d hold >= DECODE_BATCH_MAX rows after ev_tap_done sync.
        let (q_sl, d_sl) = unsafe {
            (
                core::slice::from_raw_parts(q_bytes.as_ptr() as *const i8, n_rows * d),
                core::slice::from_raw_parts(d_bytes.as_ptr() as *const f32, n_rows * nb),
            )
        };
        for (r, row) in self.pending_log_drain.iter().enumerate() {
            if row.slot_id >= self.ring_logs.len() {
                continue;
            }
            self.ring_logs[row.slot_id].append_committed_tokens(&[row.tok], row.pos);
            self.ring_logs[row.slot_id].record_logged_row(
                row.pos,
                &q_sl[r * d..(r + 1) * d],
                &d_sl[r * nb..(r + 1) * nb],
            );
            if row.wrote_ring {
                self.ring_logs[row.slot_id].mark_slot_written(row.pos);
            }
        }
        self.pending_log_drain.clear();
        Ok(())
    }

    pub fn reset_slot(&mut self, slot_id: usize) {
        let _ = self.drain_pending_tap_log();
        if slot_id < self.ring_logs.len() {
            let _ = self.ring_logs[slot_id].begin_request(&[], 0);
        }
        if self.ring_logs.len() == 1 {
            if let Some(vm) = self.vocab_map.as_mut() {
                vm.clear_dynamic();
            }
        }
        if self.ring_owner_slot == Some(slot_id) {
            self.ring_owner_slot = None;
        }
        if let Some(p) = self.pending_spec_taps.get_mut(slot_id) {
            *p = None;
        }
    }

    pub fn clone_slot_log_prefix(&mut self, src_slot: usize, dst_slot: usize, cp_len: usize) {
        let _ = self.drain_pending_tap_log();
        if src_slot >= self.ring_logs.len()
            || dst_slot >= self.ring_logs.len()
            || src_slot == dst_slot
        {
            return;
        }
        let ckpt = self.ring_logs[src_slot].snapshot();
        if self.ring_logs[dst_slot].restore(&ckpt).is_ok() {
            let hist: Vec<i32> = self.ring_logs[dst_slot]
                .current_history()
                .iter()
                .take(cp_len)
                .copied()
                .collect();
            let _ = self.ring_logs[dst_slot].begin_request(&hist, hist.len());
            self.ring_logs[dst_slot].invalidate_ring();
        }
        if self.ring_owner_slot == Some(dst_slot) {
            self.ring_owner_slot = None;
        }
        if let Some(p) = self.pending_spec_taps.get_mut(dst_slot) {
            *p = None;
        }
    }

    pub fn observe_context_tokens(&mut self, tokens: &[i32]) {
        if let Some(vm) = self.vocab_map.as_mut() {
            let _ = vm.observe_tokens(tokens);
        }
    }

    pub fn flush_vocab_map_dirty(&mut self, stream: &CudaStream) -> Result<(), String> {
        let (Some(vm), Some(buf)) = (self.vocab_map.as_mut(), self.draft_vocab_ids.as_ref()) else {
            return Ok(());
        };
        if let Some((lo, hi)) = vm.take_dirty_range() {
            buf.upload_at_async(lo * 4, &vm.ids()[lo..hi], stream)?;
        }
        Ok(())
    }

    pub fn snapshot_checkpoint(&mut self, slot_id: usize, prefix_hash: u64) {
        let _ = self.drain_pending_tap_log();
        if slot_id >= self.ring_logs.len() {
            return;
        }
        if self.ring_checkpoints.len() >= DFLASH2_MAX_CHECKPOINTS
            && !self.ring_checkpoints.contains_key(&prefix_hash)
        {
            if let Some(&first_k) = self.ring_checkpoints.keys().next() {
                self.ring_checkpoints.remove(&first_k);
            }
        }
        self.ring_checkpoints
            .insert(prefix_hash, self.ring_logs[slot_id].snapshot());
    }

    pub fn restore_checkpoint(
        &mut self,
        slot_id: usize,
        prefix_hash: u64,
        tokens: &[i32],
    ) -> Result<(), String> {
        self.drain_pending_tap_log()?;
        if slot_id >= self.ring_logs.len() {
            return Ok(());
        }
        if let Some(ckpt) = self.ring_checkpoints.get(&prefix_hash).cloned() {
            self.ring_logs[slot_id].restore(&ckpt)?;
            self.ring_logs[slot_id].invalidate_ring();
        } else {
            let _ = self.ring_logs[slot_id].begin_request(tokens, tokens.len());
        }
        if self.ring_owner_slot == Some(slot_id) {
            self.ring_owner_slot = None;
        }
        if let Some(p) = self.pending_spec_taps.get_mut(slot_id) {
            *p = None;
        }
        Ok(())
    }

    pub fn on_spec_rollback(&mut self, slot_id: usize, restored_seq_len: usize) {
        let _ = self.drain_pending_tap_log();
        if let Some(p) = self.pending_spec_taps.get_mut(slot_id) {
            *p = None;
        }
        if slot_id < self.ring_logs.len() {
            let cur_hist: Vec<i32> = self.ring_logs[slot_id]
                .current_history()
                .iter()
                .take(restored_seq_len)
                .copied()
                .collect();
            if self.ring_logs[slot_id].have_ctx() > restored_seq_len as i64
                || self.ring_logs[slot_id].current_history().len() > restored_seq_len
            {
                let _ = self.ring_logs[slot_id].begin_request(&cur_hist, cur_hist.len());
                if self.ring_owner_slot == Some(slot_id) {
                    self.ring_owner_slot = None;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_linear(
    k: &Kernels,
    blob_base: u64,
    r: Dflash2TensorRef,
    x_f32: u64,
    x_q8: u64,
    y_f32: u64,
    m: usize,
    stream: &CudaStream,
) -> Result<(), String> {
    if m == 0 {
        return Ok(());
    }
    let n_rows = r.rows;
    let k_cols = r.cols;
    let w_ptr = blob_base + r.offset;
    let nb = k_cols / 32;
    let grid_x = ((n_rows + 7) / 8) as u32;
    let mut off = 0usize;
    while off < m {
        let chunk = (m - off).min(DECODE_BATCH_MAX);
        let mut w = w_ptr;
        let mut x = match r.dtype {
            Dflash2Dtype::F32 => x_f32 + (off * k_cols * 4) as u64,
            Dflash2Dtype::Q4_0 | Dflash2Dtype::Q8_0 => {
                x_q8 + (off * nb * Q8_1_BLOCK_BYTES) as u64
            }
            other => return Err(format!("dflash2: unsupported matrix dtype {other:?}")),
        };
        let mut y = y_f32 + (off * n_rows * 4) as u64;
        let mut mi = chunk as i32;
        let mut ni = n_rows as i32;
        let mut ki = k_cols as i32;
        let mut p = [
            &mut w as *mut u64 as *mut c_void,
            &mut x as *mut u64 as *mut c_void,
            &mut y as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        let func = match r.dtype {
            Dflash2Dtype::Q4_0 => &k.dflash2_gemv_q4_0_soa,
            Dflash2Dtype::Q8_0 => &k.gemv_q8_0_soa,
            Dflash2Dtype::F32 => &k.gemv_f32,
            other => return Err(format!("dflash2: unsupported matrix dtype {other:?}")),
        };
        // SAFETY: Argument types match k_dflash2_gemv_q4_0_soa_q8_1 / k_gemv_{q8_0_soa,f32} ABI.
        unsafe {
            func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
        }
        off += chunk;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_fc_part(
    k: &Kernels,
    blob_base: u64,
    r: Dflash2TensorRef,
    x_f32: u64,
    x_q8: u64,
    y_f32: u64,
    m: usize,
    k0: usize,
    k_len: usize,
    add_flag: bool,
    stream: &CudaStream,
) -> Result<(), String> {
    if m == 0 {
        return Ok(());
    }
    let mut w = blob_base + r.offset;
    let mut x = match r.dtype {
        Dflash2Dtype::F32 => x_f32,
        Dflash2Dtype::Q4_0 | Dflash2Dtype::Q8_0 => x_q8,
        other => return Err(format!("dflash2: unsupported fc dtype {other:?}")),
    };
    let mut y = y_f32;
    let mut mi = m as i32;
    let mut ni = r.rows as i32;
    let mut kt = r.cols as i32;
    let mut k0i = k0 as i32;
    let mut kli = k_len as i32;
    let mut add = if add_flag { 1i32 } else { 0i32 };
    let mut p = [
        &mut w as *mut u64 as *mut c_void,
        &mut x as *mut u64 as *mut c_void,
        &mut y as *mut u64 as *mut c_void,
        &mut mi as *mut i32 as *mut c_void,
        &mut ni as *mut i32 as *mut c_void,
        &mut kt as *mut i32 as *mut c_void,
        &mut k0i as *mut i32 as *mut c_void,
        &mut kli as *mut i32 as *mut c_void,
        &mut add as *mut i32 as *mut c_void,
    ];
    let gx = ((r.rows + 7) / 8) as u32;
    let gy = ((m + 7) / 8) as u32;
    let func = match r.dtype {
        Dflash2Dtype::Q4_0 => &k.dflash2_fc_part_q4_0_soa,
        Dflash2Dtype::Q8_0 => &k.dflash2_fc_part_q8_0_soa,
        Dflash2Dtype::F32 => &k.dflash2_fc_part_f32,
        other => return Err(format!("dflash2: unsupported fc dtype {other:?}")),
    };
    // SAFETY: Argument types match k_dflash2_fc_part_* ABI.
    unsafe { func.launch((gx, gy, 1), (256, 1, 1), 0, stream, &mut p) }
}

#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_rmsnorm_q8_1(
    k: &Kernels,
    x_f32: u64,
    w_f32: u64,
    y_f32: u64,
    y_q8: u64,
    m: usize,
    dim: usize,
    eps: f32,
    stream: &CudaStream,
) -> Result<(), String> {
    let mut x = x_f32;
    let mut w = w_f32;
    let mut yf = y_f32;
    let mut yq = y_q8;
    let mut mi = m as i32;
    let mut di = dim as i32;
    let mut ep = eps;
    let mut p = [
        &mut x as *mut u64 as *mut c_void,
        &mut w as *mut u64 as *mut c_void,
        &mut yf as *mut u64 as *mut c_void,
        &mut yq as *mut u64 as *mut c_void,
        &mut mi as *mut i32 as *mut c_void,
        &mut di as *mut i32 as *mut c_void,
        &mut ep as *mut f32 as *mut c_void,
    ];
    // SAFETY: Argument types match k_dflash2_rmsnorm_q8_1 ABI.
    unsafe {
        k.dflash2_rmsnorm_q8_1
            .launch((m as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_ingest_h_ctx(
    df: &Dflash2GpuState,
    k: &Kernels,
    h_f32: u64,
    h_q8: u64,
    m: usize,
    positions_ptr: u64,
    pos0: usize,
    stream: &CudaStream,
) -> Result<(), String> {
    launch_dflash2_ingest_h_ctx_for_slot(df, k, 0, h_f32, h_q8, m, positions_ptr, pos0, stream)
}

#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_ingest_h_ctx_for_slot(
    df: &Dflash2GpuState,
    k: &Kernels,
    slot_id: usize,
    h_f32: u64,
    h_q8: u64,
    m: usize,
    positions_ptr: u64,
    pos0: usize,
    stream: &CudaStream,
) -> Result<(), String> {
    if m == 0 {
        return Ok(());
    }
    let blob = df.blob.as_device_ptr();
    let k_buf = df.k_buf.as_device_ptr();
    let v_buf = df.v_buf.as_device_ptr();
    let nkv = df.cfg.kv_heads;
    let hd = df.cfg.head_dim;
    let eps = df.cfg.eps as f32;
    let theta = df.cfg.rope_theta as f32;
    for l in 0..df.cfg.layers {
        let ld = &df.layout.layers[l];
        launch_dflash2_linear(k, blob, ld.k_proj, h_f32, h_q8, k_buf, m, stream)?;
        launch_dflash2_linear(k, blob, ld.v_proj, h_f32, h_q8, v_buf, m, stream)?;
        let mut kr = k_buf;
        let mut vr = v_buf;
        let mut kn = df.tensor_ptr(ld.k_norm);
        let mut pos_p = positions_ptr;
        let mut p0 = pos0 as i32;
        let mut rk = df.ring_k_layer_for_slot(slot_id, l);
        let mut rv = df.ring_v_layer_for_slot(slot_id, l);
        let mut mi = m as i32;
        let mut nkvi = nkv as i32;
        let mut hdi = hd as i32;
        let mut rslots = DFLASH2_RING_SLOTS as i32;
        let mut ep = eps;
        let mut th = theta;
        let mut p = [
            &mut kr as *mut u64 as *mut c_void,
            &mut vr as *mut u64 as *mut c_void,
            &mut kn as *mut u64 as *mut c_void,
            &mut pos_p as *mut u64 as *mut c_void,
            &mut p0 as *mut i32 as *mut c_void,
            &mut rk as *mut u64 as *mut c_void,
            &mut rv as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut nkvi as *mut i32 as *mut c_void,
            &mut hdi as *mut i32 as *mut c_void,
            &mut rslots as *mut i32 as *mut c_void,
            &mut ep as *mut f32 as *mut c_void,
            &mut th as *mut f32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_dflash2_ctx_kv_write_f16 ABI.
        unsafe {
            k.dflash2_ctx_kv_write_f16.launch(
                (nkv as u32, m as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut p,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_head_subset(
    k: &Kernels,
    output_weight: &DevWeight,
    vocab_ids_ptr: u64,
    n_sub: usize,
    x_f32: u64,
    x_q8: u64,
    y_f32: u64,
    m: usize,
    stream: &CudaStream,
) -> Result<(), String> {
    let mut w = output_weight.dptr();
    let mut vids = vocab_ids_ptr;
    let mut x = if ty_uses_f32_act(output_weight.ty) {
        x_f32
    } else {
        x_q8
    };
    let mut y = y_f32;
    let mut mi = m as i32;
    let mut nsi = n_sub as i32;
    let mut ki = output_weight.n_cols as i32;

    if output_weight.ty == GgmlType::Q8_0 && output_weight.is_q8_soa {
        let mut vf = output_weight.n_rows as i32;
        let mut p = [
            &mut w as *mut u64 as *mut c_void,
            &mut vids as *mut u64 as *mut c_void,
            &mut x as *mut u64 as *mut c_void,
            &mut y as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut nsi as *mut i32 as *mut c_void,
            &mut vf as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        let gx = ((n_sub + 7) / 8) as u32;
        // SAFETY: Argument types match k_dflash2_head_subset_q8_0_soa ABI.
        return unsafe {
            k.dflash2_head_subset_q8_0_soa
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut p)
        };
    }

    let (func, block_x, rows_per_cta) = match output_weight.ty {
        GgmlType::F32 => (&k.dflash2_head_subset_f32, 256u32, 8usize),
        GgmlType::F16 => (&k.dflash2_head_subset_f16, 256u32, 8usize),
        GgmlType::BF16 => (&k.dflash2_head_subset_bf16, 128u32, 4usize),
        GgmlType::Q8_0 => (&k.dflash2_head_subset_q8_0, 256u32, 8usize),
        GgmlType::Q4_K => (&k.dflash2_head_subset_q4_k, 256u32, 8usize),
        GgmlType::Q5_K => (&k.dflash2_head_subset_q5_k, 256u32, 8usize),
        GgmlType::Q6_K => (&k.dflash2_head_subset_q6_k, 256u32, 8usize),
        GgmlType::IQ4_NL => (&k.dflash2_head_subset_iq4_nl, 256u32, 8usize),
        GgmlType::IQ4_XS => (&k.dflash2_head_subset_iq4_xs, 256u32, 8usize),
        other => {
            return Err(format!(
                "dflash2: unsupported output_weight quant {other:?} for subset head"
            ))
        }
    };
    let gx = ((n_sub + rows_per_cta - 1) / rows_per_cta) as u32;
    let mut p = [
        &mut w as *mut u64 as *mut c_void,
        &mut vids as *mut u64 as *mut c_void,
        &mut x as *mut u64 as *mut c_void,
        &mut y as *mut u64 as *mut c_void,
        &mut mi as *mut i32 as *mut c_void,
        &mut nsi as *mut i32 as *mut c_void,
        &mut ki as *mut i32 as *mut c_void,
    ];
    // SAFETY: Argument types match k_dflash2_head_subset_* ABI.
    unsafe { func.launch((gx, 1, 1), (block_x, 1, 1), 0, stream, &mut p) }
}

#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_draft_graph_body(
    df: &Dflash2GpuState,
    k: &Kernels,
    token_embd: &DevWeight,
    output_weight: &DevWeight,
    block_size: usize,
    fallback_logits_ptr: u64,
    stream: &CudaStream,
) -> Result<(), String> {
    let b = block_size;
    let draft_rows = b - 1;
    let n = df.cfg.hidden;
    let nh = df.cfg.heads;
    let nkv = df.cfg.kv_heads;
    let hd = df.cfg.head_dim;
    let inter = df.cfg.inter;
    let ks = df.cfg.conv_kernel;
    let gs = df.cfg.conv_group;
    let eps = df.cfg.eps as f32;
    let theta = df.cfg.rope_theta as f32;
    let blob = df.blob.as_device_ptr();

    let params_ptr = df.step_params.as_device_ptr();
    let h_buf = df.h_buf.as_device_ptr();
    let xn_f32 = df.xn_f32.as_device_ptr();
    let xn_q8 = df.xn_q8.as_device_ptr();
    let x_conv_f32 = df.x_conv_f32.as_device_ptr();
    let x_conv_q8 = df.x_conv_q8.as_device_ptr();
    let conv_dyn = df.conv_dyn.as_device_ptr();
    let q_buf = df.q_buf.as_device_ptr();
    let k_buf = df.k_buf.as_device_ptr();
    let v_buf = df.v_buf.as_device_ptr();
    let attn_out = df.attn_out.as_device_ptr();
    let attn_q8 = df.attn_q8.as_device_ptr();
    let o_proj_buf = df.o_proj_buf.as_device_ptr();
    let mlp_g = df.mlp_g.as_device_ptr();
    let mlp_u = df.mlp_u.as_device_ptr();
    let mlp_mid_q8 = df.mlp_mid_q8.as_device_ptr();
    let mlp_dn = df.mlp_dn.as_device_ptr();
    let final_h_f32 = df.final_h_f32.as_device_ptr();
    let final_h_q8 = df.final_h_q8.as_device_ptr();

    let embd_ty = ty_to_embed_code(token_embd.ty)
        .ok_or_else(|| format!("dflash2: unsupported token_embd quant {:?}", token_embd.ty))?;
    {
        let mut tbl = token_embd.dptr();
        let mut ids = params_ptr;
        let mut out = h_buf;
        let mut mi = b as i32;
        let mut di = n as i32;
        let mut tc = embd_ty;
        let mut p = [
            &mut tbl as *mut u64 as *mut c_void,
            &mut ids as *mut u64 as *mut c_void,
            &mut out as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut tc as *mut i32 as *mut c_void,
        ];
        let gx = ((n + 255) / 256) as u32;
        // SAFETY: Argument types match k_embed_gather_rows_f32 ABI (tok_ids at offset 0 of Dflash2StepParams).
        unsafe {
            k.embed_gather_rows_f32
                .launch((gx, b as u32, 1), (256, 1, 1), 0, stream, &mut p)?;
        }
    }

    let nb_h = (n / 32) as u32;
    let gx_h256 = ((n + 255) / 256) as u32;

    for l in 0..df.cfg.layers {
        let ld = &df.layout.layers[l];
        launch_dflash2_rmsnorm_q8_1(
            k,
            h_buf,
            df.tensor_ptr(ld.input_ln),
            xn_f32,
            xn_q8,
            b,
            n,
            eps,
            stream,
        )?;
        launch_dflash2_linear(k, blob, ld.attn_conv_proj, xn_f32, xn_q8, conv_dyn, b, stream)?;
        {
            let mut x = xn_f32;
            let mut dyn_p = conv_dyn;
            let mut base_p = df.tensor_ptr(ld.attn_conv_base);
            let mut yf = x_conv_f32;
            let mut yq = x_conv_q8;
            let mut bi = b as i32;
            let mut ni = n as i32;
            let mut ksi = ks as i32;
            let mut gsi = gs as i32;
            let mut p = [
                &mut x as *mut u64 as *mut c_void,
                &mut dyn_p as *mut u64 as *mut c_void,
                &mut base_p as *mut u64 as *mut c_void,
                &mut yf as *mut u64 as *mut c_void,
                &mut yq as *mut u64 as *mut c_void,
                &mut bi as *mut i32 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ksi as *mut i32 as *mut c_void,
                &mut gsi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_dflash2_conv_prep_q8_1 ABI.
            unsafe {
                k.dflash2_conv_prep_q8_1
                    .launch((nb_h, b as u32, 1), (32, 1, 1), 0, stream, &mut p)?;
            }
        }
        launch_dflash2_linear(k, blob, ld.q_proj, x_conv_f32, x_conv_q8, q_buf, b, stream)?;
        launch_dflash2_linear(k, blob, ld.k_proj, x_conv_f32, x_conv_q8, k_buf, b, stream)?;
        launch_dflash2_linear(k, blob, ld.v_proj, x_conv_f32, x_conv_q8, v_buf, b, stream)?;
        {
            let mut qp = q_buf;
            let mut kp = k_buf;
            let mut qn = df.tensor_ptr(ld.q_norm);
            let mut kn = df.tensor_ptr(ld.k_norm);
            let mut sp = params_ptr;
            let mut bi = b as i32;
            let mut nhi = nh as i32;
            let mut nkvi = nkv as i32;
            let mut hdi = hd as i32;
            let mut ep = eps;
            let mut th = theta;
            let mut p = [
                &mut qp as *mut u64 as *mut c_void,
                &mut kp as *mut u64 as *mut c_void,
                &mut qn as *mut u64 as *mut c_void,
                &mut kn as *mut u64 as *mut c_void,
                &mut sp as *mut u64 as *mut c_void,
                &mut bi as *mut i32 as *mut c_void,
                &mut nhi as *mut i32 as *mut c_void,
                &mut nkvi as *mut i32 as *mut c_void,
                &mut hdi as *mut i32 as *mut c_void,
                &mut ep as *mut f32 as *mut c_void,
                &mut th as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_dflash2_qk_norm_rope ABI.
            unsafe {
                k.dflash2_qk_norm_rope.launch(
                    ((nh + nkv) as u32, b as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut qp = q_buf;
            let mut kp = k_buf;
            let mut vp = v_buf;
            let mut rk = df.ring_k_ptrs[l].as_device_ptr();
            let mut rv = df.ring_v_ptrs[l].as_device_ptr();
            let mut sp = params_ptr;
            let mut op = attn_out;
            let mut bi = b as i32;
            let mut nhi = nh as i32;
            let mut nkvi = nkv as i32;
            let mut hdi = hd as i32;
            let mut rs = DFLASH2_RING_SLOTS as i32;
            let mut win = df.cfg.window as i32;
            let mut p = [
                &mut qp as *mut u64 as *mut c_void,
                &mut kp as *mut u64 as *mut c_void,
                &mut vp as *mut u64 as *mut c_void,
                &mut rk as *mut u64 as *mut c_void,
                &mut rv as *mut u64 as *mut c_void,
                &mut sp as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut bi as *mut i32 as *mut c_void,
                &mut nhi as *mut i32 as *mut c_void,
                &mut nkvi as *mut i32 as *mut c_void,
                &mut hdi as *mut i32 as *mut c_void,
                &mut rs as *mut i32 as *mut c_void,
                &mut win as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_dflash2_sw_gqa_attn_indexed ABI.
            unsafe {
                k.dflash2_sw_gqa_attn_indexed.launch(
                    (nh as u32, b as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        if ld.o_proj.dtype != Dflash2Dtype::F32 {
            let k_dim = nh * hd;
            let n_blks = (b * k_dim) / 32;
            let mut src = attn_out;
            let mut dst = attn_q8;
            let mut rows_i = b as i32;
            let mut ki = k_dim as i32;
            let mut p = [
                &mut src as *mut u64 as *mut c_void,
                &mut dst as *mut u64 as *mut c_void,
                &mut rows_i as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_quantize_q8_1(x, dst, rows, K) ABI.
            unsafe {
                k.quantize_q8_1.launch(
                    (((n_blks + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        launch_dflash2_linear(k, blob, ld.o_proj, attn_out, attn_q8, o_proj_buf, b, stream)?;
        {
            let mut x = o_proj_buf;
            let mut dyn_p = conv_dyn;
            let mut base_p = df.tensor_ptr(ld.attn_conv_base);
            let mut h = h_buf;
            let mut bi = b as i32;
            let mut ni = n as i32;
            let mut ksi = ks as i32;
            let mut gsi = gs as i32;
            let mut p = [
                &mut x as *mut u64 as *mut c_void,
                &mut dyn_p as *mut u64 as *mut c_void,
                &mut base_p as *mut u64 as *mut c_void,
                &mut h as *mut u64 as *mut c_void,
                &mut bi as *mut i32 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ksi as *mut i32 as *mut c_void,
                &mut gsi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_dflash2_conv_finish_add ABI.
            unsafe {
                k.dflash2_conv_finish_add
                    .launch((gx_h256, b as u32, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }

        launch_dflash2_rmsnorm_q8_1(
            k,
            h_buf,
            df.tensor_ptr(ld.post_attn_ln),
            xn_f32,
            xn_q8,
            b,
            n,
            eps,
            stream,
        )?;
        launch_dflash2_linear(k, blob, ld.mlp_conv_proj, xn_f32, xn_q8, conv_dyn, b, stream)?;
        {
            let mut x = xn_f32;
            let mut dyn_p = conv_dyn;
            let mut base_p = df.tensor_ptr(ld.mlp_conv_base);
            let mut yf = x_conv_f32;
            let mut yq = x_conv_q8;
            let mut bi = b as i32;
            let mut ni = n as i32;
            let mut ksi = ks as i32;
            let mut gsi = gs as i32;
            let mut p = [
                &mut x as *mut u64 as *mut c_void,
                &mut dyn_p as *mut u64 as *mut c_void,
                &mut base_p as *mut u64 as *mut c_void,
                &mut yf as *mut u64 as *mut c_void,
                &mut yq as *mut u64 as *mut c_void,
                &mut bi as *mut i32 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ksi as *mut i32 as *mut c_void,
                &mut gsi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_dflash2_conv_prep_q8_1 ABI.
            unsafe {
                k.dflash2_conv_prep_q8_1
                    .launch((nb_h, b as u32, 1), (32, 1, 1), 0, stream, &mut p)?;
            }
        }
        launch_dflash2_linear(k, blob, ld.gate_proj, x_conv_f32, x_conv_q8, mlp_g, b, stream)?;
        launch_dflash2_linear(k, blob, ld.up_proj, x_conv_f32, x_conv_q8, mlp_u, b, stream)?;
        if ld.down_proj.dtype == Dflash2Dtype::F32 {
            let total = b * inter;
            let mut gp = mlp_g;
            let mut up = mlp_u;
            let mut dp = mlp_g;
            let mut ni = total as i32;
            let mut p = [
                &mut gp as *mut u64 as *mut c_void,
                &mut up as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_swiglu_f32(gate, up, out, n) ABI.
            unsafe {
                k.swiglu_f32.launch(
                    (((total + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
            launch_dflash2_linear(k, blob, ld.down_proj, mlp_g, mlp_mid_q8, mlp_dn, b, stream)?;
        } else {
            let n_blks = (b * inter) / 32;
            let mut gp = mlp_g;
            let mut up = mlp_u;
            let mut mq = mlp_mid_q8;
            let mut rows_i = b as i32;
            let mut ki = inter as i32;
            let mut p = [
                &mut gp as *mut u64 as *mut c_void,
                &mut up as *mut u64 as *mut c_void,
                &mut mq as *mut u64 as *mut c_void,
                &mut rows_i as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_swiglu_q8_1(gate, up, out_q8, rows, K) ABI.
            unsafe {
                k.swiglu_q8_1.launch(
                    (((n_blks + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
            launch_dflash2_linear(k, blob, ld.down_proj, mlp_g, mlp_mid_q8, mlp_dn, b, stream)?;
        }
        {
            let mut x = mlp_dn;
            let mut dyn_p = conv_dyn;
            let mut base_p = df.tensor_ptr(ld.mlp_conv_base);
            let mut h = h_buf;
            let mut bi = b as i32;
            let mut ni = n as i32;
            let mut ksi = ks as i32;
            let mut gsi = gs as i32;
            let mut p = [
                &mut x as *mut u64 as *mut c_void,
                &mut dyn_p as *mut u64 as *mut c_void,
                &mut base_p as *mut u64 as *mut c_void,
                &mut h as *mut u64 as *mut c_void,
                &mut bi as *mut i32 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ksi as *mut i32 as *mut c_void,
                &mut gsi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_dflash2_conv_finish_add ABI.
            unsafe {
                k.dflash2_conv_finish_add
                    .launch((gx_h256, b as u32, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
    }

    launch_dflash2_rmsnorm_q8_1(
        k,
        h_buf,
        df.tensor_ptr(df.layout.norm),
        final_h_f32,
        final_h_q8,
        b,
        n,
        eps,
        stream,
    )?;

    let out_h_f32 = final_h_f32 + (n * 4) as u64;
    let out_h_q8 = final_h_q8 + ((n / 32) * Q8_1_BLOCK_BYTES) as u64;

    launch_dflash2_linear(
        k,
        blob,
        df.layout.sel_hidden_proj,
        out_h_f32,
        out_h_q8,
        df.sel_hp.as_device_ptr(),
        draft_rows,
        stream,
    )?;

    let (logits_ptr, vocab_ids_ptr, n_vocab_eff) = if let (Some(ids_buf), Some(lg_buf)) =
        (df.draft_vocab_ids.as_ref(), df.draft_logits.as_ref())
    {
        launch_dflash2_head_subset(
            k,
            output_weight,
            ids_buf.as_device_ptr(),
            df.draft_vocab_len,
            out_h_f32,
            out_h_q8,
            lg_buf.as_device_ptr(),
            draft_rows,
            stream,
        )?;
        (
            lg_buf.as_device_ptr(),
            ids_buf.as_device_ptr(),
            df.draft_vocab_len,
        )
    } else {
        let mut w = output_weight.dptr();
        let mut x = if ty_uses_f32_act(output_weight.ty) {
            out_h_f32
        } else {
            out_h_q8
        };
        let mut y = fallback_logits_ptr;
        let mut mi = draft_rows as i32;
        let mut ni = output_weight.n_rows as i32;
        let mut ki = output_weight.n_cols as i32;
        let (func, block_x, rows_per_cta) = match output_weight.ty {
            GgmlType::F32 => (&k.gemv_f32, 256u32, 8usize),
            GgmlType::F16 => (&k.gemv_f16, 256u32, 8usize),
            GgmlType::BF16 => (&k.gemv_bf16, 128u32, 4usize),
            GgmlType::Q8_0 if output_weight.is_q8_soa => (&k.gemv_q8_0_soa, 256u32, 8usize),
            GgmlType::Q8_0 => (&k.gemv_q8_0, 256u32, 8usize),
            GgmlType::Q4_K => (&k.gemv_q4_k, 256u32, 8usize),
            GgmlType::Q5_K => (&k.gemv_q5_k, 256u32, 8usize),
            GgmlType::Q6_K => (&k.gemv_q6_k, 256u32, 8usize),
            GgmlType::IQ4_NL => (&k.gemv_iq4_nl, 256u32, 8usize),
            GgmlType::IQ4_XS => (&k.gemv_iq4_xs, 256u32, 8usize),
            other => {
                return Err(format!(
                    "dflash2: unsupported output_weight quant {other:?} for full head"
                ))
            }
        };
        let gx = ((output_weight.n_rows + rows_per_cta - 1) / rows_per_cta) as u32;
        let mut p = [
            &mut w as *mut u64 as *mut c_void,
            &mut x as *mut u64 as *mut c_void,
            &mut y as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_gemv_* ABI.
        unsafe { func.launch((gx, 1, 1), (block_x, 1, 1), 0, stream, &mut p)? };
        (fallback_logits_ptr, 0u64, df.cfg.vocab)
    };

    let k_sel = df.cfg.top_k.min(n_vocab_eff);
    let n_parts = ARGMAX_PARTS.min(((n_vocab_eff + 255) / 256).max(1));
    {
        let mut lg = logits_ptr;
        let mut vids = vocab_ids_ptr;
        let mut pid = df.topk_part_ids.as_device_ptr();
        let mut pval = df.topk_part_vals.as_device_ptr();
        let mut nr = draft_rows as i32;
        let mut nv = n_vocab_eff as i32;
        let mut ks_i = k_sel as i32;
        let mut p = [
            &mut lg as *mut u64 as *mut c_void,
            &mut vids as *mut u64 as *mut c_void,
            &mut pid as *mut u64 as *mut c_void,
            &mut pval as *mut u64 as *mut c_void,
            &mut nr as *mut i32 as *mut c_void,
            &mut nv as *mut i32 as *mut c_void,
            &mut ks_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_dflash2_topk_s1 ABI.
        unsafe {
            k.dflash2_topk_s1.launch(
                (n_parts as u32, draft_rows as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut p,
            )?;
        }
    }
    {
        let mut pid = df.topk_part_ids.as_device_ptr();
        let mut pval = df.topk_part_vals.as_device_ptr();
        let mut oid = df.topk_ids.as_device_ptr();
        let mut oval = df.topk_vals.as_device_ptr();
        let mut nr = draft_rows as i32;
        let mut np = n_parts as i32;
        let mut ks_i = k_sel as i32;
        let mut p = [
            &mut pid as *mut u64 as *mut c_void,
            &mut pval as *mut u64 as *mut c_void,
            &mut oid as *mut u64 as *mut c_void,
            &mut oval as *mut u64 as *mut c_void,
            &mut nr as *mut i32 as *mut c_void,
            &mut np as *mut i32 as *mut c_void,
            &mut ks_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_dflash2_topk_s2 ABI.
        unsafe {
            k.dflash2_topk_s2.launch(
                (draft_rows as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut p,
            )?;
        }
    }
    if let Some(ss) = df.short_sel.as_ref() {
        let mut sp = params_ptr;
        let mut spcb = ss.short_pred_cb.as_device_ptr();
        let mut sscb = ss.short_succ_cb.as_device_ptr();
        let mut hpcb = ss.host_pred_cb.as_device_ptr();
        let mut hscb = ss.host_succ_cb.as_device_ptr();
        let mut tts = ss.tok_to_short.as_device_ptr();
        let mut shp = df.sel_hp.as_device_ptr();
        let mut tids = df.topk_ids.as_device_ptr();
        let mut tvals = df.topk_vals.as_device_ptr();
        let mut op = df.out_path.as_device_ptr();
        let mut ot = df.out_top1.as_device_ptr();
        let mut opr = df.out_probs.as_device_ptr();
        let mut dr = draft_rows as i32;
        let mut rk = df.cfg.rank as i32;
        let mut ks_i = k_sel as i32;
        let mut cbd = dflash2_cb_dtype_code(df.layout.sel_pred_cb.dtype);
        let mut p = [
            &mut sp as *mut u64 as *mut c_void,
            &mut spcb as *mut u64 as *mut c_void,
            &mut sscb as *mut u64 as *mut c_void,
            &mut hpcb as *mut u64 as *mut c_void,
            &mut hscb as *mut u64 as *mut c_void,
            &mut tts as *mut u64 as *mut c_void,
            &mut shp as *mut u64 as *mut c_void,
            &mut tids as *mut u64 as *mut c_void,
            &mut tvals as *mut u64 as *mut c_void,
            &mut op as *mut u64 as *mut c_void,
            &mut ot as *mut u64 as *mut c_void,
            &mut opr as *mut u64 as *mut c_void,
            &mut dr as *mut i32 as *mut c_void,
            &mut rk as *mut i32 as *mut c_void,
            &mut ks_i as *mut i32 as *mut c_void,
            &mut cbd as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_dflash2_select_path_shortlist ABI.
        unsafe {
            k.dflash2_select_path_shortlist
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
        }
    } else {
        let mut sp = params_ptr;
        let mut pcb = df.tensor_ptr(df.layout.sel_pred_cb);
        let mut scb = df.tensor_ptr(df.layout.sel_succ_cb);
        let mut shp = df.sel_hp.as_device_ptr();
        let mut tids = df.topk_ids.as_device_ptr();
        let mut tvals = df.topk_vals.as_device_ptr();
        let mut op = df.out_path.as_device_ptr();
        let mut ot = df.out_top1.as_device_ptr();
        let mut opr = df.out_probs.as_device_ptr();
        let mut dr = draft_rows as i32;
        let mut rk = df.cfg.rank as i32;
        let mut ks_i = k_sel as i32;
        let mut cbd = dflash2_cb_dtype_code(df.layout.sel_pred_cb.dtype);
        let mut p = [
            &mut sp as *mut u64 as *mut c_void,
            &mut pcb as *mut u64 as *mut c_void,
            &mut scb as *mut u64 as *mut c_void,
            &mut shp as *mut u64 as *mut c_void,
            &mut tids as *mut u64 as *mut c_void,
            &mut tvals as *mut u64 as *mut c_void,
            &mut op as *mut u64 as *mut c_void,
            &mut ot as *mut u64 as *mut c_void,
            &mut opr as *mut u64 as *mut c_void,
            &mut dr as *mut i32 as *mut c_void,
            &mut rk as *mut i32 as *mut c_void,
            &mut ks_i as *mut i32 as *mut c_void,
            &mut cbd as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_dflash2_select_path ABI.
        unsafe {
            k.dflash2_select_path
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
        }
    }
    Ok(())
}

impl Qwen4Runtime {
    pub fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    pub fn dflash2_reset_slot(&mut self, slot_id: usize) {
        if let Some(df) = self.dflash2.as_mut() {
            df.reset_slot(slot_id);
            df.release_slot_ring(slot_id, &self.stream_compute);
        }
    }

    pub(crate) fn dflash2_clone_slot_prefix_d2d(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        cp_len: usize,
    ) -> Result<(), String> {
        let Some(df) = self.dflash2.as_mut() else {
            return Ok(());
        };
        df.drain_pending_tap_log()?;
        if src_slot >= df.ring_logs.len() || dst_slot >= df.ring_logs.len() || src_slot == dst_slot {
            return Ok(());
        }
        let dst_dedicated = df.ensure_slot_ring(&self.ctx, dst_slot, &self.stream_compute);
        let src_has_ring = df.has_dedicated_ring(src_slot) || df.ring_owner_slot == Some(src_slot);
        let src_ring_idx = if df.has_dedicated_ring(src_slot) {
            src_slot
        } else {
            0
        };
        if dst_dedicated && src_has_ring && src_ring_idx != dst_slot {
            let ring_bytes = df.ring_total_bytes();
            let src_k = df.ring_k_layer_for_slot(src_ring_idx, 0);
            let src_v = df.ring_v_layer_for_slot(src_ring_idx, 0);
            let dst_k = df.ring_k_layer_for_slot(dst_slot, 0);
            let dst_v = df.ring_v_layer_for_slot(dst_slot, 0);
            // SAFETY: Both dedicated DFlash2 ring buffers are sized ring_bytes.
            unsafe {
                self.stream_compute
                    .copy_dtod_raw_async(dst_k, src_k, ring_bytes)?;
                self.stream_compute
                    .copy_dtod_raw_async(dst_v, src_v, ring_bytes)?;
            }
            let ckpt = df.ring_logs[src_slot].snapshot();
            if df.ring_logs[dst_slot].restore(&ckpt).is_ok() {
                let hist: Vec<i32> = df.ring_logs[dst_slot]
                    .current_history()
                    .iter()
                    .take(cp_len)
                    .copied()
                    .collect();
                let _ = df.ring_logs[dst_slot].begin_request(&hist, hist.len());
            } else {
                df.clone_slot_log_prefix(src_slot, dst_slot, cp_len);
            }
            if let Some(p) = df.pending_spec_taps.get_mut(dst_slot) {
                *p = None;
            }
        } else {
            df.clone_slot_log_prefix(src_slot, dst_slot, cp_len);
        }
        Ok(())
    }

    pub(crate) fn dflash2_record_pending_spec(
        &mut self,
        slot_id: usize,
        start_pos: usize,
        tokens: &[i32],
    ) {
        self.dflash2_record_pending_spec_at(slot_id, start_pos, tokens, 0);
    }

    pub(crate) fn dflash2_record_pending_spec_at(
        &mut self,
        slot_id: usize,
        start_pos: usize,
        tokens: &[i32],
        row_off: usize,
    ) {
        if let Some(df) = self.dflash2.as_mut() {
            if slot_id >= df.pending_spec_taps.len() {
                df.pending_spec_taps.resize(slot_id + 1, None);
            }
            df.pending_spec_taps[slot_id] = Some(PendingSpecTaps {
                slot_id,
                start_pos,
                tokens: tokens.to_vec(),
                row_off,
            });
        }
    }

    pub(crate) fn dflash2_accum_prefill_tap(
        &self,
        tap_slot: usize,
        res_hc: u64,
        chunk_len: usize,
    ) -> Result<(), String> {
        let Some(df) = self.dflash2.as_ref() else {
            return Ok(());
        };
        if chunk_len == 0 {
            return Ok(());
        }
        let hc_dim = self.cfg.hc_dim();
        let skip_head = chunk_len.saturating_sub(df.fc_accum_cap);
        let eff_len = chunk_len - skip_head;
        let res_hc_base = res_hc + (skip_head * hc_dim * 4) as u64;
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let stream = &self.stream_compute;
        let blob = df.blob.as_device_ptr();
        let tmp_f32 = df.xn_f32.as_device_ptr();
        let tmp_q8 = df.xn_q8.as_device_ptr();
        let fc_accum = df.fc_accum_f32.as_device_ptr();
        let need_q8 = df.layout.fc.dtype != Dflash2Dtype::F32;

        let mut off = 0usize;
        while off < eff_len {
            let sub_m = (eff_len - off).min(df.ingest_cap);
            {
                let mut rh = res_hc_base + (off * hc_dim * 4) as u64;
                let mut dst = tmp_f32;
                let mut mi = sub_m as i32;
                let mut di = d as i32;
                let mut hci = hc as i32;
                let mut ts = 0i32;
                let mut nt = 1i32;
                let mut p = [
                    &mut rh as *mut u64 as *mut c_void,
                    &mut dst as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut hci as *mut i32 as *mut c_void,
                    &mut ts as *mut i32 as *mut c_void,
                    &mut nt as *mut i32 as *mut c_void,
                ];
                let gx = ((sub_m * d + 255) / 256) as u32;
                // SAFETY: Argument types match k_hc_mean_tap_f32 ABI.
                unsafe {
                    self.k
                        .hc_mean_tap_f32
                        .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            if need_q8 {
                let n_blks = (sub_m * d) / 32;
                let mut src = tmp_f32;
                let mut dst = tmp_q8;
                let mut rows_i = sub_m as i32;
                let mut ki = d as i32;
                let mut p = [
                    &mut src as *mut u64 as *mut c_void,
                    &mut dst as *mut u64 as *mut c_void,
                    &mut rows_i as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_quantize_q8_1(x, dst, rows, K) ABI.
                unsafe {
                    self.k.quantize_q8_1.launch(
                        (((n_blks + 3) / 4) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            launch_dflash2_fc_part(
                &self.k,
                blob,
                df.layout.fc,
                tmp_f32,
                tmp_q8,
                fc_accum + (off * d * 4) as u64,
                sub_m,
                tap_slot * d,
                d,
                tap_slot > 0,
                stream,
            )?;
            off += sub_m;
        }
        Ok(())
    }

    pub(crate) fn dflash2_ingest_prefill_fc_accum(
        &mut self,
        slot_id: usize,
        start_pos: usize,
        tokens: &[i32],
    ) -> Result<(), String> {
        if self.dflash2.is_none() || tokens.is_empty() {
            return Ok(());
        }
        let t0 = Instant::now();
        let d = self.cfg.n_embd;
        let nb = d / 32;
        let chunk_len = tokens.len();
        let stream = &self.stream_compute;
        let k_ref = &self.k;
        let df = self.dflash2.as_mut().unwrap();
        df.drain_pending_tap_log()?;
        if slot_id >= df.ring_logs.len() {
            return Ok(());
        }
        let eps = df.cfg.eps as f32;
        let hn_ptr = df.tensor_ptr(df.layout.hidden_norm);
        df.observe_context_tokens(tokens);
        let skip_head = chunk_len.saturating_sub(df.fc_accum_cap);
        let eff_len = chunk_len - skip_head;
        let eff_start_pos = start_pos + skip_head;
        let ring_start = eff_len.saturating_sub(df.cfg.window);
        let has_ded = df.ensure_slot_ring(&self.ctx, slot_id, stream);
        let write_ring = has_ded || df.ring_owner_slot.is_none() || df.ring_owner_slot == Some(slot_id);
        let ring_slot = if has_ded {
            slot_id
        } else {
            if write_ring && df.ring_owner_slot.is_none() {
                df.ring_owner_slot = Some(slot_id);
            }
            0
        };
        df.ring_logs[slot_id].append_committed_tokens(tokens, start_pos as i64);

        let mut off = 0usize;
        while off < eff_len {
            let sub_m = (eff_len - off).min(df.ingest_cap);
            let fc_src = df.fc_accum_f32.as_device_ptr() + (off * d * 4) as u64;
            let h_f32 = df.h_buf.as_device_ptr();
            let h_q8 = df.xn_q8.as_device_ptr();
            launch_dflash2_rmsnorm_q8_1(k_ref, fc_src, hn_ptr, h_f32, h_q8, sub_m, d, eps, stream)?;
            {
                let mut hf = h_f32;
                let mut oq = df.log_q_dev.as_device_ptr();
                let mut od = df.log_d_dev.as_device_ptr();
                let mut mi = sub_m as i32;
                let mut hi = d as i32;
                let mut p = [
                    &mut hf as *mut u64 as *mut c_void,
                    &mut oq as *mut u64 as *mut c_void,
                    &mut od as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut hi as *mut i32 as *mut c_void,
                ];
                let gx = (((sub_m * nb) + 3) / 4) as u32;
                // SAFETY: Argument types match k_dflash2_pack_log_q8_0 ABI.
                unsafe {
                    k_ref
                        .dflash2_pack_log_q8_0
                        .launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
                }
            }
            let sub_end = off + sub_m;
            if write_ring && sub_end > ring_start {
                let skip = ring_start.saturating_sub(off);
                let ring_m = sub_m - skip;
                launch_dflash2_ingest_h_ctx_for_slot(
                    df,
                    k_ref,
                    ring_slot,
                    h_f32 + (skip * d * 4) as u64,
                    h_q8 + (skip * nb * Q8_1_BLOCK_BYTES) as u64,
                    ring_m,
                    0,
                    eff_start_pos + off + skip,
                    stream,
                )?;
            }
            df.log_q_dev
                .download_at_async(0, &mut df.h_log_q[..sub_m * d], stream)?;
            df.log_d_dev
                .download_at_async(0, &mut df.h_log_d[..sub_m * nb], stream)?;
            stream.synchronize()?;
            for r in 0..sub_m {
                let p_abs = (eff_start_pos + off + r) as i64;
                df.ring_logs[slot_id].record_logged_row(
                    p_abs,
                    &df.h_log_q[r * d..(r + 1) * d],
                    &df.h_log_d[r * nb..(r + 1) * nb],
                );
                if write_ring && (off + r) >= ring_start {
                    df.ring_logs[slot_id].mark_slot_written(p_abs);
                }
            }
            off += sub_m;
        }
        df.ingest_us = df.ingest_us.saturating_add(t0.elapsed().as_micros() as u64);
        Ok(())
    }

    pub(crate) fn dflash2_ingest_taps_small(
        &mut self,
        slot_id: usize,
        start_pos: usize,
        tokens: &[i32],
    ) -> Result<(), String> {
        self.dflash2_ingest_taps_small_at(slot_id, start_pos, tokens, 0)
    }

    pub(crate) fn dflash2_ingest_taps_small_at(
        &mut self,
        slot_id: usize,
        start_pos: usize,
        tokens: &[i32],
        row_off: usize,
    ) -> Result<(), String> {
        let m = tokens.len();
        if self.dflash2.is_none() || m == 0 || row_off + m > DECODE_BATCH_MAX {
            return Ok(());
        }
        let t0 = Instant::now();
        let d = self.cfg.n_embd;
        let nb = d / 32;
        let compute_stream = &self.stream_compute;
        let k_ref = &self.k;
        let df = self.dflash2.as_mut().unwrap();
        df.drain_pending_tap_log()?;
        if slot_id >= df.ring_logs.len() {
            return Ok(());
        }
        df.observe_context_tokens(tokens);
        if let Some(p) = df.pending_spec_taps.get_mut(slot_id) {
            *p = None;
        }
        df.ev_tap_ready.record(compute_stream)?;
        df.stream_tap.wait_event(&df.ev_tap_ready)?;
        let tap_dim = df.cfg.tap_dim();
        let taps_ptr = self.scratch.dflash2_taps.as_device_ptr() + (row_off * tap_dim * 4) as u64;
        let blob = df.blob.as_device_ptr();
        let taps_q8 = df.taps_q8_tmp.as_device_ptr();
        let fc_out = df.xn_f32.as_device_ptr();
        let h_f32 = df.h_buf.as_device_ptr();
        let h_q8 = df.xn_q8.as_device_ptr();

        if df.layout.fc.dtype != Dflash2Dtype::F32 {
            let n_blks = (m * tap_dim) / 32;
            let mut src = taps_ptr;
            let mut dst = taps_q8;
            let mut rows_i = m as i32;
            let mut ki = tap_dim as i32;
            let mut p = [
                &mut src as *mut u64 as *mut c_void,
                &mut dst as *mut u64 as *mut c_void,
                &mut rows_i as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_quantize_q8_1(x, dst, rows, K) ABI.
            unsafe {
                k_ref.quantize_q8_1.launch(
                    (((n_blks + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    &df.stream_tap,
                    &mut p,
                )?;
            }
        }
        launch_dflash2_linear(
            k_ref,
            blob,
            df.layout.fc,
            taps_ptr,
            taps_q8,
            fc_out,
            m,
            &df.stream_tap,
        )?;
        launch_dflash2_rmsnorm_q8_1(
            k_ref,
            fc_out,
            df.tensor_ptr(df.layout.hidden_norm),
            h_f32,
            h_q8,
            m,
            d,
            df.cfg.eps as f32,
            &df.stream_tap,
        )?;
        {
            let mut hf = h_f32;
            let mut oq = df.log_q_dev.as_device_ptr();
            let mut od = df.log_d_dev.as_device_ptr();
            let mut mi = m as i32;
            let mut hi = d as i32;
            let mut p = [
                &mut hf as *mut u64 as *mut c_void,
                &mut oq as *mut u64 as *mut c_void,
                &mut od as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hi as *mut i32 as *mut c_void,
            ];
            let gx = (((m * nb) + 3) / 4) as u32;
            // SAFETY: Argument types match k_dflash2_pack_log_q8_0 ABI.
            unsafe {
                k_ref.dflash2_pack_log_q8_0.launch(
                    (gx, 1, 1),
                    (128, 1, 1),
                    0,
                    &df.stream_tap,
                    &mut p,
                )?;
            }
        }
        let has_ded = df.ensure_slot_ring_on_tap(&self.ctx, slot_id);
        let write_ring = has_ded || df.ring_owner_slot.is_none() || df.ring_owner_slot == Some(slot_id);
        let ring_slot = if has_ded {
            slot_id
        } else {
            if write_ring && df.ring_owner_slot.is_none() {
                df.ring_owner_slot = Some(slot_id);
            }
            0
        };
        if write_ring {
            launch_dflash2_ingest_h_ctx_for_slot(
                df,
                k_ref,
                ring_slot,
                h_f32,
                h_q8,
                m,
                0,
                start_pos,
                &df.stream_tap,
            )?;
        }
        df.log_q_dev
            .download_at_async(0, &mut df.h_tap_log_q.as_mut_slice()[..m * d], &df.stream_tap)?;
        df.log_d_dev.download_at_async(
            0,
            &mut df.h_tap_log_d.as_mut_slice()[..m * nb * 4],
            &df.stream_tap,
        )?;
        df.ev_tap_done.record(&df.stream_tap)?;
        df.tap_inflight = true;
        df.pending_log_drain.clear();
        for r in 0..m {
            df.pending_log_drain.push(PendingTapLogRow {
                slot_id,
                pos: (start_pos + r) as i64,
                tok: tokens[r],
                wrote_ring: write_ring,
            });
        }
        df.ingest_us = df.ingest_us.saturating_add(t0.elapsed().as_micros() as u64);
        Ok(())
    }

    pub(crate) fn dflash2_ingest_taps_batch(
        &mut self,
        slot_ids: &[usize],
        positions: &[usize],
        tokens: &[i32],
    ) -> Result<(), String> {
        let m = tokens.len();
        if self.dflash2.is_none() || m == 0 || m > DECODE_BATCH_MAX {
            return Ok(());
        }
        let t0 = Instant::now();
        let d = self.cfg.n_embd;
        let nb = d / 32;
        let taps_ptr = self.scratch.dflash2_taps.as_device_ptr();
        let compute_stream = &self.stream_compute;
        let k_ref = &self.k;
        let df = self.dflash2.as_mut().unwrap();
        df.drain_pending_tap_log()?;
        df.observe_context_tokens(tokens);
        df.ev_tap_ready.record(compute_stream)?;
        df.stream_tap.wait_event(&df.ev_tap_ready)?;
        let tap_dim = df.cfg.tap_dim();
        let blob = df.blob.as_device_ptr();
        let taps_q8 = df.taps_q8_tmp.as_device_ptr();
        let fc_out = df.xn_f32.as_device_ptr();
        let h_f32 = df.h_buf.as_device_ptr();
        let h_q8 = df.xn_q8.as_device_ptr();

        if df.layout.fc.dtype != Dflash2Dtype::F32 {
            let n_blks = (m * tap_dim) / 32;
            let mut src = taps_ptr;
            let mut dst = taps_q8;
            let mut rows_i = m as i32;
            let mut ki = tap_dim as i32;
            let mut p = [
                &mut src as *mut u64 as *mut c_void,
                &mut dst as *mut u64 as *mut c_void,
                &mut rows_i as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_quantize_q8_1(x, dst, rows, K) ABI.
            unsafe {
                k_ref.quantize_q8_1.launch(
                    (((n_blks + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    &df.stream_tap,
                    &mut p,
                )?;
            }
        }
        launch_dflash2_linear(
            k_ref,
            blob,
            df.layout.fc,
            taps_ptr,
            taps_q8,
            fc_out,
            m,
            &df.stream_tap,
        )?;
        launch_dflash2_rmsnorm_q8_1(
            k_ref,
            fc_out,
            df.tensor_ptr(df.layout.hidden_norm),
            h_f32,
            h_q8,
            m,
            d,
            df.cfg.eps as f32,
            &df.stream_tap,
        )?;
        {
            let mut hf = h_f32;
            let mut oq = df.log_q_dev.as_device_ptr();
            let mut od = df.log_d_dev.as_device_ptr();
            let mut mi = m as i32;
            let mut hi = d as i32;
            let mut p = [
                &mut hf as *mut u64 as *mut c_void,
                &mut oq as *mut u64 as *mut c_void,
                &mut od as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hi as *mut i32 as *mut c_void,
            ];
            let gx = (((m * nb) + 3) / 4) as u32;
            // SAFETY: Argument types match k_dflash2_pack_log_q8_0 ABI.
            unsafe {
                k_ref
                    .dflash2_pack_log_q8_0
                    .launch((gx, 1, 1), (128, 1, 1), 0, &df.stream_tap, &mut p)?;
            }
        }
        for &sid in slot_ids {
            let _ = df.ensure_slot_ring_on_tap(&self.ctx, sid);
        }
        df.pending_log_drain.clear();
        for bi in 0..m {
            let sid = slot_ids[bi];
            let has_ded = df.has_dedicated_ring(sid);
            let wrote_ring = has_ded || df.ring_owner_slot == Some(sid);
            if wrote_ring {
                let rslot = if has_ded { sid } else { 0 };
                launch_dflash2_ingest_h_ctx_for_slot(
                    df,
                    k_ref,
                    rslot,
                    h_f32 + (bi * d * 4) as u64,
                    h_q8 + (bi * nb * Q8_1_BLOCK_BYTES) as u64,
                    1,
                    0,
                    positions[bi],
                    &df.stream_tap,
                )?;
            }
            df.pending_log_drain.push(PendingTapLogRow {
                slot_id: sid,
                pos: positions[bi] as i64,
                tok: tokens[bi],
                wrote_ring,
            });
        }
        df.log_q_dev
            .download_at_async(0, &mut df.h_tap_log_q.as_mut_slice()[..m * d], &df.stream_tap)?;
        df.log_d_dev.download_at_async(
            0,
            &mut df.h_tap_log_d.as_mut_slice()[..m * nb * 4],
            &df.stream_tap,
        )?;
        df.ev_tap_done.record(&df.stream_tap)?;
        df.tap_inflight = true;
        df.ingest_us = df.ingest_us.saturating_add(t0.elapsed().as_micros() as u64);
        Ok(())
    }

    pub fn dflash2_commit_accepted(
        &mut self,
        slot_id: usize,
        accepted_len: usize,
    ) -> Result<(), String> {
        let Some(pending) = self.dflash2.as_mut().and_then(|df| {
            df.pending_spec_taps
                .get_mut(slot_id)
                .and_then(Option::take)
        }) else {
            return Ok(());
        };
        if accepted_len == 0 {
            return Ok(());
        }
        let take_n = accepted_len.min(pending.tokens.len());
        self.dflash2_ingest_taps_small_at(
            slot_id,
            pending.start_pos,
            &pending.tokens[..take_n],
            pending.row_off,
        )
    }

    fn dflash2_ensure_ring_synced(&mut self, slot_id: usize) -> Result<(), String> {
        if self.dflash2.is_none() || slot_id >= self.slots.len() {
            return Ok(());
        }
        let seq_len = self.slots[slot_id].seq_len;
        let hist = &self.slots[slot_id].token_history;
        let d = self.cfg.n_embd;
        let nb = d / 32;
        let stream = &self.stream_compute;
        let k_ref = &self.k;
        let df = self.dflash2.as_mut().unwrap();
        df.drain_pending_tap_log()?;
        if slot_id >= df.ring_logs.len() {
            return Ok(());
        }

        let has_ded = df.ensure_slot_ring(&self.ctx, slot_id, stream);
        let ring_slot = if has_ded { slot_id } else { 0 };
        let switched_owner = !has_ded && df.ring_owner_slot != Some(slot_id);
        if switched_owner {
            df.ring_logs[slot_id].invalidate_ring();
            df.ring_owner_slot = Some(slot_id);
        }
        let need_plan = switched_owner
            || df.ring_logs[slot_id].have_ctx() != seq_len as i64
            || df.ring_logs[slot_id].current_history().len() != seq_len;
        if !need_plan {
            return Ok(());
        }

        let plan = df.ring_logs[slot_id].begin_request(hist, seq_len);
        if plan.rebuild_positions.is_empty() {
            return Ok(());
        }
        let mut off = 0usize;
        while off < plan.rebuild_positions.len() {
            let sub_m = (plan.rebuild_positions.len() - off).min(df.ingest_cap);
            let pos_slice = &plan.rebuild_positions[off..off + sub_m];
            let (q_rows, d_rows) = df.ring_logs[slot_id].gather_rebuild_rows(pos_slice)?;
            df.log_q_dev.upload_at_async(0, &q_rows, stream)?;
            df.log_d_dev.upload_at_async(0, &d_rows, stream)?;
            df.rebuild_pos_dev.upload_at_async(0, pos_slice, stream)?;
            {
                let mut iq = df.log_q_dev.as_device_ptr();
                let mut id = df.log_d_dev.as_device_ptr();
                let mut of = df.h_buf.as_device_ptr();
                let mut oq = df.xn_q8.as_device_ptr();
                let mut mi = sub_m as i32;
                let mut hi = d as i32;
                let mut p = [
                    &mut iq as *mut u64 as *mut c_void,
                    &mut id as *mut u64 as *mut c_void,
                    &mut of as *mut u64 as *mut c_void,
                    &mut oq as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut hi as *mut i32 as *mut c_void,
                ];
                let gx = (((sub_m * nb) + 3) / 4) as u32;
                // SAFETY: Argument types match k_dflash2_unpack_log_q8_0 ABI.
                unsafe {
                    k_ref
                        .dflash2_unpack_log_q8_0
                        .launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
                }
            }
            launch_dflash2_ingest_h_ctx_for_slot(
                df,
                k_ref,
                ring_slot,
                df.h_buf.as_device_ptr(),
                df.xn_q8.as_device_ptr(),
                sub_m,
                df.rebuild_pos_dev.as_device_ptr(),
                0,
                stream,
            )?;
            stream.synchronize()?;
            for &pos in pos_slice {
                df.ring_logs[slot_id].mark_slot_written(pos as i64);
            }
            off += sub_m;
        }
        Ok(())
    }

    pub fn dflash2_draft_k(
        &mut self,
        slot_id: usize,
        anchor_token: i32,
        k_steps: usize,
    ) -> Result<MtpDraftResult, String> {
        self.ctx.set_current()?;
        if self.dflash2.is_none() || k_steps == 0 || slot_id >= self.slots.len() {
            return Ok(MtpDraftResult::default());
        }
        self.ensure_spec_committed(slot_id)?;
        let seq_len = self.slots[slot_id].seq_len;
        if let Some(pending_len) = self.dflash2.as_ref().and_then(|df| {
            df.pending_spec_taps
                .get(slot_id)
                .and_then(|o| o.as_ref())
                .and_then(|p| {
                    if p.slot_id == slot_id && p.start_pos + p.tokens.len() == seq_len {
                        Some(p.tokens.len())
                    } else {
                        None
                    }
                })
        }) {
            self.dflash2_commit_accepted(slot_id, pending_len)?;
        }
        self.dflash2_ensure_ring_synced(slot_id)?;

        let t0 = Instant::now();
        let max_k = self.dflash2.as_ref().unwrap().cfg.block - 1;
        let draft_rows = k_steps.min(max_k).min(DFLASH2_MAX_DRAFTS);
        let block_size = draft_rows + 1;
        let start_pos = self.slots[slot_id].seq_len;
        let (window, mask_tok, causal_flag, ring_slot_i) = {
            let df = self.dflash2.as_mut().unwrap();
            df.observe_context_tokens(&[anchor_token]);
            df.flush_vocab_map_dirty(&self.stream_compute)?;
            (
                df.cfg.window,
                df.cfg.mask_token,
                if df.cfg.causal { 1i32 } else { 0i32 },
                if df.has_dedicated_ring(slot_id) {
                    slot_id as i32
                } else {
                    0i32
                },
            )
        };
        let c_lo = start_pos.saturating_sub(window.saturating_sub(1));
        let c_len = start_pos - c_lo;

        let mut step = Dflash2StepParams {
            tok_ids: [mask_tok; 8],
            start_pos: start_pos as i32,
            c_lo: c_lo as i32,
            c_len: c_len as i32,
            anchor_tok: anchor_token,
            pad: [ring_slot_i, causal_flag, 0, 0],
        };
        step.tok_ids[0] = anchor_token;

        let stream = &self.stream_compute;
        self.dflash2
            .as_ref()
            .unwrap()
            .step_params
            .upload_async(&[step], stream)?;

        let fallback_logits = self.scratch.logits.as_device_ptr();
        if self.rt_cfg.use_cuda_graphs {
            let key = DecodeGraphKey {
                slot_id: 0,
                layer: 0,
                phase: PHASE_DFLASH2_DRAFT,
                batch_m: block_size,
            };
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(stream)?;
                self.stats.graph_launches += 1;
                self.dflash2.as_mut().unwrap().graph_hits += 1;
            } else {
                stream.begin_capture()?;
                let cap_res = launch_dflash2_draft_graph_body(
                    self.dflash2.as_ref().unwrap(),
                    &self.k,
                    &self.token_embd,
                    &self.output_weight,
                    block_size,
                    fallback_logits,
                    stream,
                );
                if let Err(e) = cap_res {
                    let _ = stream.end_capture_instantiate();
                    return Err(e);
                }
                let exec = stream.end_capture_instantiate()?;
                exec.launch(stream)?;
                self.graphs.insert(key, exec);
                self.stats.graph_launches += 1;
            }
        } else {
            launch_dflash2_draft_graph_body(
                self.dflash2.as_ref().unwrap(),
                &self.k,
                &self.token_embd,
                &self.output_weight,
                block_size,
                fallback_logits,
                stream,
            )?;
        }

        let mut path = vec![0i32; draft_rows];
        let mut probs = vec![0.0f32; draft_rows];
        let df = self.dflash2.as_mut().unwrap();
        df.out_path.download_at_async(0, &mut path, stream)?;
        df.out_probs.download_at_async(0, &mut probs, stream)?;
        stream.synchronize()?;

        let elapsed_us = t0.elapsed().as_micros() as u64;
        df.draft_calls = df.draft_calls.saturating_add(1);
        df.draft_us = df.draft_us.saturating_add(elapsed_us);
        self.stats.mtp_us = self.stats.mtp_us.saturating_add(elapsed_us);

        Ok(MtpDraftResult {
            draft_tokens: path,
            draft_probs: probs,
            elapsed_us,
        })
    }
}
