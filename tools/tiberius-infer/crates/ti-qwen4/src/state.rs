use std::collections::BTreeMap;

use ti_cuda::ffi::CUdeviceptr;
use ti_cuda::{CudaBuffer, CudaContext, CudaStream, CudaVmmChunk, CudaVmmRange, HostMappedMmap};

use crate::config::Qwen4Config;

pub const QSA_KV_HEAD_Q8_BYTES: usize = 272;
pub const QSA_IDX_RAW_RING_LEN: usize = 4;
pub const DEFAULT_CHECKPOINT_POOL_BYTES: usize = 2usize * 1024 * 1024 * 1024;
pub const QSA_KV_CLOCK_PAGE_TOKENS: usize = 32;
pub const QSA_KV_CLOCK_SLOTS_PER_LAYER: usize = 528;
pub const QSA_VMM_INIT_TOKENS: usize = 16_384;
pub const QSA_VMM_GROW_STEP_TOKENS: usize = 16_384;

pub struct QsaKvClockLayer {
    pub host_kv: HostMappedMmap,
    pub vram_kv: CudaBuffer,
    pub page_table: CudaBuffer,
    pub slot_block: CudaBuffer,
    pub slot_stamp: CudaBuffer,
    pub slot_ref: CudaBuffer,
    pub miss_block: CudaBuffer,
    pub miss_slot: CudaBuffer,
    pub ctl: CudaBuffer,
    pub n_slots: usize,
    pub page_bytes: usize,
    pub n_pages: usize,
}

impl QsaKvClockLayer {
    pub fn alloc(
        ctx: &CudaContext,
        max_ctx: usize,
        kv_row_bytes: usize,
        prefer_numa: Option<u32>,
        stream: &CudaStream,
    ) -> Result<Self, String> {
        let kv_layer_bytes = max_ctx
            .checked_mul(kv_row_bytes)
            .ok_or_else(|| "QSA clock-cache KV byte size overflow".to_string())?;
        let page_bytes = QSA_KV_CLOCK_PAGE_TOKENS * kv_row_bytes;
        let n_pages = (max_ctx + QSA_KV_CLOCK_PAGE_TOKENS - 1) / QSA_KV_CLOCK_PAGE_TOKENS;
        let n_slots = QSA_KV_CLOCK_SLOTS_PER_LAYER.min(n_pages.max(64));

        let host_kv = ctx.alloc_host_mapped_numa_preferred(kv_layer_bytes, prefer_numa)?;
        let vram_kv = ctx.alloc_bytes(n_slots * page_bytes)?;
        let page_table = ctx.alloc_bytes(n_pages.max(1) * 4)?;
        let slot_block = ctx.alloc_bytes(n_slots * 4)?;
        let slot_stamp = ctx.alloc_bytes(n_slots * 4)?;
        let slot_ref = ctx.alloc_bytes(n_slots * 4)?;
        let miss_block = ctx.alloc_bytes(n_slots * 4)?;
        let miss_slot = ctx.alloc_bytes(n_slots * 4)?;
        let ctl = ctx.alloc_bytes(8 * 4)?;

        let s = Self {
            host_kv,
            vram_kv,
            page_table,
            slot_block,
            slot_stamp,
            slot_ref,
            miss_block,
            miss_slot,
            ctl,
            n_slots,
            page_bytes,
            n_pages,
        };
        s.reset(stream)?;
        Ok(s)
    }

    pub fn reset(&self, stream: &CudaStream) -> Result<(), String> {
        // SAFETY: page_table, slot_block, and slot_stamp are valid allocated device buffers of exact bytes().
        unsafe {
            stream.memset_d8_raw_async(self.page_table.as_device_ptr(), 0xff, self.page_table.bytes())?;
            stream.memset_d8_raw_async(self.slot_block.as_device_ptr(), 0xff, self.slot_block.bytes())?;
            stream.memset_d8_raw_async(self.slot_stamp.as_device_ptr(), 0xff, self.slot_stamp.bytes())?;
        }
        self.slot_ref.memset_zero_async(0, self.slot_ref.bytes(), stream)?;
        self.ctl.memset_zero_async(0, self.ctl.bytes(), stream)
    }

    pub fn vram_bytes(&self) -> usize {
        self.vram_kv.bytes()
            + self.page_table.bytes()
            + self.slot_block.bytes()
            + self.slot_stamp.bytes()
            + self.slot_ref.bytes()
            + self.miss_block.bytes()
            + self.miss_slot.bytes()
            + self.ctl.bytes()
    }
}

pub enum QsaKvStorage {
    Vram(Vec<CudaBuffer>),
    VmmElastic {
        ranges: Vec<CudaVmmRange>,
        row_bytes: usize,
        max_ctx: usize,
    },
    HostUva(Vec<HostMappedMmap>),
    ClockCache(Vec<QsaKvClockLayer>),
}

impl QsaKvStorage {
    #[inline]
    pub fn as_device_ptr(&self, idx: usize) -> CUdeviceptr {
        match self {
            Self::Vram(v) => v[idx].as_device_ptr(),
            Self::VmmElastic { ranges, .. } => ranges[idx].as_device_ptr(),
            Self::HostUva(h) => h[idx].as_device_ptr(),
            Self::ClockCache(c) => c[idx].vram_kv.as_device_ptr(),
        }
    }

    #[inline]
    pub fn vram_ptr(&self, idx: usize) -> CUdeviceptr {
        match self {
            Self::Vram(v) => v[idx].as_device_ptr(),
            Self::VmmElastic { ranges, .. } => ranges[idx].as_device_ptr(),
            Self::HostUva(_) => 0,
            Self::ClockCache(c) => c[idx].vram_kv.as_device_ptr(),
        }
    }

    #[inline]
    pub fn host_ptr(&self, idx: usize) -> CUdeviceptr {
        match self {
            Self::Vram(_) | Self::VmmElastic { .. } => 0,
            Self::HostUva(h) => h[idx].as_device_ptr(),
            Self::ClockCache(c) => c[idx].host_kv.as_device_ptr(),
        }
    }

    #[inline]
    pub fn clock_layer(&self, idx: usize) -> Option<&QsaKvClockLayer> {
        match self {
            Self::ClockCache(c) => c.get(idx),
            _ => None,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Vram(v) => v.len(),
            Self::VmmElastic { ranges, .. } => ranges.len(),
            Self::HostUva(h) => h.len(),
            Self::ClockCache(c) => c.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn is_host_uva(&self) -> bool {
        matches!(self, Self::HostUva(_) | Self::ClockCache(_))
    }

    #[inline]
    pub fn is_vmm_elastic(&self) -> bool {
        matches!(self, Self::VmmElastic { .. })
    }

    pub fn needed_vmm_chunks(&self, needed_tokens: usize) -> usize {
        if needed_tokens == 0 {
            return 0;
        }
        let Self::VmmElastic {
            ranges,
            row_bytes,
            max_ctx,
        } = self
        else {
            return 0;
        };
        if ranges.is_empty() {
            return 0;
        }
        let target_toks = needed_tokens
            .div_ceil(QSA_VMM_GROW_STEP_TOKENS)
            .saturating_mul(QSA_VMM_GROW_STEP_TOKENS)
            .min(*max_ctx);
        let target_bytes = target_toks.saturating_mul(*row_bytes);
        let gran = ranges[0].granularity();
        let want_chunks_per_layer = target_bytes
            .max(gran)
            .div_ceil(gran)
            .min(ranges[0].capacity_chunks());
        ranges
            .iter()
            .map(|r| want_chunks_per_layer.saturating_sub(r.mapped_chunks()))
            .sum()
    }

    pub fn grow_vmm_to(
        &mut self,
        ctx: &CudaContext,
        needed_tokens: usize,
        donor_chunks: &mut Vec<CudaVmmChunk>,
    ) -> Result<usize, String> {
        if needed_tokens == 0 {
            return Ok(0);
        }
        let Self::VmmElastic {
            ranges,
            row_bytes,
            max_ctx,
        } = self
        else {
            return Ok(0);
        };
        if ranges.is_empty() {
            return Ok(0);
        }
        let target_toks = needed_tokens
            .div_ceil(QSA_VMM_GROW_STEP_TOKENS)
            .saturating_mul(QSA_VMM_GROW_STEP_TOKENS)
            .min(*max_ctx);
        let target_bytes = target_toks.saturating_mul(*row_bytes);
        let gran = ranges[0].granularity();
        let want_per_layer = target_bytes
            .max(gran)
            .div_ceil(gran)
            .min(ranges[0].capacity_chunks());
        let mut added = 0usize;
        for r in ranges.iter_mut() {
            while r.mapped_chunks() < want_per_layer {
                let ch = match donor_chunks.pop() {
                    Some(c) => c,
                    None => ctx.create_vmm_chunk(gran)?,
                };
                if let Err((_c, e)) = r.map_chunk(ch) {
                    return Err(e);
                }
                added += 1;
            }
        }
        Ok(added)
    }

    pub fn shrink_vmm_to(&mut self, keep_tokens: usize) -> Result<Vec<CudaVmmChunk>, String> {
        let Self::VmmElastic {
            ranges,
            row_bytes,
            max_ctx,
        } = self
        else {
            return Ok(Vec::new());
        };
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        let gran = ranges[0].granularity();
        let want_per_layer = if keep_tokens == 0 {
            0usize
        } else {
            let target_toks = keep_tokens
                .div_ceil(QSA_VMM_GROW_STEP_TOKENS)
                .saturating_mul(QSA_VMM_GROW_STEP_TOKENS)
                .min(*max_ctx);
            target_toks
                .saturating_mul(*row_bytes)
                .max(gran)
                .div_ceil(gran)
                .min(ranges[0].capacity_chunks())
        };
        let mut out = Vec::new();
        for r in ranges.iter_mut() {
            while r.mapped_chunks() > want_per_layer {
                if let Some(ch) = r.unmap_pop()? {
                    out.push(ch);
                } else {
                    break;
                }
            }
        }
        Ok(out)
    }

    pub fn reset(&self, stream: &CudaStream) -> Result<(), String> {
        if let Self::ClockCache(layers) = self {
            for l in layers {
                l.reset(stream)?;
            }
        }
        Ok(())
    }

    pub fn vram_bytes(&self) -> usize {
        match self {
            Self::Vram(v) => v.iter().map(CudaBuffer::bytes).sum(),
            Self::VmmElastic { ranges, .. } => ranges.iter().map(CudaVmmRange::mapped_bytes).sum(),
            Self::HostUva(_) => 0,
            Self::ClockCache(c) => c.iter().map(QsaKvClockLayer::vram_bytes).sum(),
        }
    }

    pub fn host_uva_bytes(&self) -> usize {
        match self {
            Self::Vram(_) | Self::VmmElastic { .. } => 0,
            Self::HostUva(h) => h.iter().map(HostMappedMmap::bytes).sum(),
            Self::ClockCache(c) => c.iter().map(|l| l.host_kv.bytes()).sum(),
        }
    }
}

pub enum QsaIdxPoolStorage {
    Vram(Vec<CudaBuffer>),
    VmmElastic {
        ranges: Vec<CudaVmmRange>,
        block_bytes: usize,
        max_blocks: usize,
    },
    HostUva(Vec<HostMappedMmap>),
}

impl QsaIdxPoolStorage {
    #[inline]
    pub fn as_device_ptr(&self, idx: usize) -> CUdeviceptr {
        match self {
            Self::Vram(v) => v[idx].as_device_ptr(),
            Self::VmmElastic { ranges, .. } => ranges[idx].as_device_ptr(),
            Self::HostUva(h) => h[idx].as_device_ptr(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Vram(v) => v.len(),
            Self::VmmElastic { ranges, .. } => ranges.len(),
            Self::HostUva(h) => h.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn is_vmm_elastic(&self) -> bool {
        matches!(self, Self::VmmElastic { .. })
    }

    pub fn needed_vmm_chunks(&self, needed_tokens: usize) -> usize {
        if needed_tokens == 0 {
            return 0;
        }
        let Self::VmmElastic {
            ranges,
            block_bytes,
            max_blocks,
        } = self
        else {
            return 0;
        };
        if ranges.is_empty() {
            return 0;
        }
        let need_blks = ((needed_tokens + 3) / 4).min(*max_blocks);
        let gran = ranges[0].granularity();
        let want_per_layer = need_blks
            .saturating_mul(*block_bytes)
            .max(gran)
            .div_ceil(gran)
            .min(ranges[0].capacity_chunks());
        ranges
            .iter()
            .map(|r| want_per_layer.saturating_sub(r.mapped_chunks()))
            .sum()
    }

    pub fn grow_vmm_to(
        &mut self,
        ctx: &CudaContext,
        needed_tokens: usize,
        donor_chunks: &mut Vec<CudaVmmChunk>,
    ) -> Result<usize, String> {
        if needed_tokens == 0 {
            return Ok(0);
        }
        let Self::VmmElastic {
            ranges,
            block_bytes,
            max_blocks,
        } = self
        else {
            return Ok(0);
        };
        if ranges.is_empty() {
            return Ok(0);
        }
        let need_blks = ((needed_tokens + 3) / 4).min(*max_blocks);
        let gran = ranges[0].granularity();
        let want_per_layer = need_blks
            .saturating_mul(*block_bytes)
            .max(gran)
            .div_ceil(gran)
            .min(ranges[0].capacity_chunks());
        let mut added = 0usize;
        for r in ranges.iter_mut() {
            while r.mapped_chunks() < want_per_layer {
                let ch = match donor_chunks.pop() {
                    Some(c) => c,
                    None => ctx.create_vmm_chunk(gran)?,
                };
                if let Err((_c, e)) = r.map_chunk(ch) {
                    return Err(e);
                }
                added += 1;
            }
        }
        Ok(added)
    }

    pub fn shrink_vmm_to(&mut self, keep_tokens: usize) -> Result<Vec<CudaVmmChunk>, String> {
        let Self::VmmElastic {
            ranges,
            block_bytes,
            max_blocks,
        } = self
        else {
            return Ok(Vec::new());
        };
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        let gran = ranges[0].granularity();
        let want_per_layer = if keep_tokens == 0 {
            0usize
        } else {
            let keep_blks = ((keep_tokens + 3) / 4).min(*max_blocks);
            keep_blks
                .saturating_mul(*block_bytes)
                .max(gran)
                .div_ceil(gran)
                .min(ranges[0].capacity_chunks())
        };
        let mut out = Vec::new();
        for r in ranges.iter_mut() {
            while r.mapped_chunks() > want_per_layer {
                if let Some(ch) = r.unmap_pop()? {
                    out.push(ch);
                } else {
                    break;
                }
            }
        }
        Ok(out)
    }

    pub fn vram_bytes(&self) -> usize {
        match self {
            Self::Vram(v) => v.iter().map(CudaBuffer::bytes).sum(),
            Self::VmmElastic { ranges, .. } => ranges.iter().map(CudaVmmRange::mapped_bytes).sum(),
            Self::HostUva(_) => 0,
        }
    }

    pub fn host_uva_bytes(&self) -> usize {
        match self {
            Self::Vram(_) | Self::VmmElastic { .. } => 0,
            Self::HostUva(h) => h.iter().map(HostMappedMmap::bytes).sum(),
        }
    }
}

#[inline]
const fn align256_state(v: usize) -> usize {
    (v + 255) & !255
}

pub enum SlotFixedStorage {
    Direct {
        gdn_s: Vec<CudaBuffer>,
        gdn_conv: Vec<CudaBuffer>,
        ple_conv: Vec<CudaBuffer>,
        qsa_idx_raw: Vec<CudaBuffer>,
    },
    VmmLazy {
        range: CudaVmmRange,
        total_bytes: usize,
        gdn_s_offs: Vec<usize>,
        gdn_conv_offs: Vec<usize>,
        ple_conv_offs: Vec<usize>,
        qsa_idx_raw_offs: Vec<usize>,
    },
}

pub struct Qwen4SlotState {
    pub slot_id: usize,
    pub max_ctx: usize,
    pub seq_len: usize,
    pub mtp_seq_len: usize,
    pub token_history: Vec<i32>,
    pub n_gdn: usize,
    pub n_ple: usize,
    pub n_qsa: usize,
    pub gdn_s_bytes: usize,
    pub gdn_conv_bytes: usize,
    pub ple_conv_bytes: usize,
    pub qsa_idx_raw_bytes: usize,
    pub kv_row_bytes: usize,
    pub idx_block_bytes: usize,
    pub fixed: SlotFixedStorage,
    pub qsa_kv: QsaKvStorage,
    pub qsa_idx_pool: QsaIdxPoolStorage,
}

impl Qwen4SlotState {
    #[allow(clippy::too_many_arguments)]
    pub fn alloc(
        ctx: &CudaContext,
        cfg: &Qwen4Config,
        slot_id: usize,
        max_ctx: usize,
        qsa_kv_host: bool,
        prefer_numa: Option<u32>,
        stream: &CudaStream,
    ) -> Result<Self, String> {
        Self::alloc_with_elastic(ctx, cfg, slot_id, max_ctx, qsa_kv_host, false, prefer_numa, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn alloc_with_elastic(
        ctx: &CudaContext,
        cfg: &Qwen4Config,
        slot_id: usize,
        max_ctx: usize,
        qsa_kv_host: bool,
        kv_grow: bool,
        prefer_numa: Option<u32>,
        stream: &CudaStream,
    ) -> Result<Self, String> {
        let n_gdn = cfg.n_gdn_trunk();
        let n_ple = cfg.ple_layers.len();
        let n_qsa = cfg.n_qsa_total();
        let gdn_s_bytes = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4;
        let gdn_conv_bytes = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.gdn_conv_ch() * 4;
        let ple_conv_bytes = cfg.ple_conv_history_len() * cfg.hc_dim() * 4;
        let idx_raw_bytes = QSA_IDX_RAW_RING_LEN * cfg.indexer_key_length * 4;
        let kv_row_bytes = cfg.n_head_kv * 2 * QSA_KV_HEAD_Q8_BYTES;
        let idx_block_bytes = cfg.indexer_key_length * 2;
        let vmm_gran = ctx.vmm_granularity()?;
        let lazy_idle_slot = slot_id > 0 && kv_grow && !qsa_kv_host && vmm_gran.is_some();

        let fixed = if lazy_idle_slot {
            let mut off = 0usize;
            let mut gdn_s_offs = Vec::with_capacity(n_gdn);
            for _ in 0..n_gdn {
                gdn_s_offs.push(off);
                off = align256_state(off + gdn_s_bytes);
            }
            let mut gdn_conv_offs = Vec::with_capacity(n_gdn);
            for _ in 0..n_gdn {
                gdn_conv_offs.push(off);
                off = align256_state(off + gdn_conv_bytes);
            }
            let mut ple_conv_offs = Vec::with_capacity(n_ple);
            if ple_conv_bytes > 0 {
                for _ in 0..n_ple {
                    ple_conv_offs.push(off);
                    off = align256_state(off + ple_conv_bytes);
                }
            }
            let mut qsa_idx_raw_offs = Vec::with_capacity(n_qsa);
            for _ in 0..n_qsa {
                qsa_idx_raw_offs.push(off);
                off = align256_state(off + idx_raw_bytes);
            }
            let total_bytes = off.max(256);
            let range = ctx.reserve_vmm_range(total_bytes)?;
            SlotFixedStorage::VmmLazy {
                range,
                total_bytes,
                gdn_s_offs,
                gdn_conv_offs,
                ple_conv_offs,
                qsa_idx_raw_offs,
            }
        } else {
            let mut gdn_s = Vec::with_capacity(n_gdn);
            let mut gdn_conv = Vec::with_capacity(n_gdn);
            for _ in 0..n_gdn {
                let s_buf = ctx.alloc_bytes(gdn_s_bytes)?;
                s_buf.memset_zero_async(0, gdn_s_bytes, stream)?;
                let c_buf = ctx.alloc_bytes(gdn_conv_bytes)?;
                c_buf.memset_zero_async(0, gdn_conv_bytes, stream)?;
                gdn_s.push(s_buf);
                gdn_conv.push(c_buf);
            }
            let mut ple_conv = Vec::with_capacity(n_ple);
            if ple_conv_bytes > 0 {
                for _ in 0..n_ple {
                    let p_buf = ctx.alloc_bytes(ple_conv_bytes)?;
                    p_buf.memset_zero_async(0, ple_conv_bytes, stream)?;
                    ple_conv.push(p_buf);
                }
            }
            let mut qsa_idx_raw = Vec::with_capacity(n_qsa);
            for _ in 0..n_qsa {
                let r_buf = ctx.alloc_bytes(idx_raw_bytes)?;
                r_buf.memset_zero_async(0, idx_raw_bytes, stream)?;
                qsa_idx_raw.push(r_buf);
            }
            SlotFixedStorage::Direct {
                gdn_s,
                gdn_conv,
                ple_conv,
                qsa_idx_raw,
            }
        };

        let kv_layer_bytes = max_ctx
            .checked_mul(kv_row_bytes)
            .ok_or_else(|| "QSA KV byte size overflow".to_string())?;
        let n_blocks = (max_ctx + 3) / 4;
        let idx_pool_bytes = n_blocks
            .checked_mul(idx_block_bytes)
            .ok_or_else(|| "QSA idx pool byte size overflow".to_string())?;

        let (qsa_kv, qsa_idx_pool) = if qsa_kv_host {
            let mut clk = Vec::with_capacity(n_qsa);
            let mut pools = Vec::with_capacity(n_qsa);
            for _ in 0..n_qsa {
                clk.push(QsaKvClockLayer::alloc(
                    ctx,
                    max_ctx,
                    kv_row_bytes,
                    prefer_numa,
                    stream,
                )?);
                pools.push(ctx.alloc_bytes(idx_pool_bytes)?);
            }
            (QsaKvStorage::ClockCache(clk), QsaIdxPoolStorage::Vram(pools))
        } else if kv_grow && vmm_gran.is_some() && (lazy_idle_slot || max_ctx > QSA_VMM_INIT_TOKENS) {
            let gran = vmm_gran.unwrap();
            let init_toks = if lazy_idle_slot {
                0usize
            } else {
                QSA_VMM_INIT_TOKENS.min(max_ctx)
            };
            let init_kv_chunks = if init_toks == 0 {
                0usize
            } else {
                (init_toks * kv_row_bytes).max(gran).div_ceil(gran)
            };
            let init_idx_chunks = if init_toks == 0 {
                0usize
            } else {
                (((init_toks + 3) / 4) * idx_block_bytes).max(gran).div_ceil(gran)
            };
            let mut kv_ranges = Vec::with_capacity(n_qsa);
            let mut idx_ranges = Vec::with_capacity(n_qsa);
            for _ in 0..n_qsa {
                let mut r = ctx.reserve_vmm_range(kv_layer_bytes)?;
                let target_c = init_kv_chunks.min(r.capacity_chunks());
                for _ in 0..target_c {
                    let ch = ctx.create_vmm_chunk(gran)?;
                    if let Err((_c, e)) = r.map_chunk(ch) {
                        return Err(e);
                    }
                }
                kv_ranges.push(r);

                let mut ir = ctx.reserve_vmm_range(idx_pool_bytes)?;
                let target_ic = init_idx_chunks.min(ir.capacity_chunks());
                for _ in 0..target_ic {
                    let ch = ctx.create_vmm_chunk(gran)?;
                    if let Err((_c, e)) = ir.map_chunk(ch) {
                        return Err(e);
                    }
                }
                idx_ranges.push(ir);
            }
            (
                QsaKvStorage::VmmElastic {
                    ranges: kv_ranges,
                    row_bytes: kv_row_bytes,
                    max_ctx,
                },
                QsaIdxPoolStorage::VmmElastic {
                    ranges: idx_ranges,
                    block_bytes: idx_block_bytes,
                    max_blocks: n_blocks,
                },
            )
        } else {
            let mut kvs = Vec::with_capacity(n_qsa);
            let mut pools = Vec::with_capacity(n_qsa);
            for _ in 0..n_qsa {
                let kv_buf = ctx.alloc_bytes(kv_layer_bytes)?;
                let pool_buf = ctx.alloc_bytes(idx_pool_bytes)?;
                kvs.push(kv_buf);
                pools.push(pool_buf);
            }
            (QsaKvStorage::Vram(kvs), QsaIdxPoolStorage::Vram(pools))
        };

        Ok(Self {
            slot_id,
            max_ctx,
            seq_len: 0,
            mtp_seq_len: 0,
            token_history: Vec::with_capacity(if lazy_idle_slot { 0 } else { max_ctx.min(8192) }),
            n_gdn,
            n_ple,
            n_qsa,
            gdn_s_bytes,
            gdn_conv_bytes,
            ple_conv_bytes,
            qsa_idx_raw_bytes: idx_raw_bytes,
            kv_row_bytes,
            idx_block_bytes,
            fixed,
            qsa_kv,
            qsa_idx_pool,
        })
    }

    #[inline]
    pub fn gdn_s_dptr(&self, gs: usize) -> CUdeviceptr {
        match &self.fixed {
            SlotFixedStorage::Direct { gdn_s, .. } => gdn_s[gs].as_device_ptr(),
            SlotFixedStorage::VmmLazy { range, gdn_s_offs, .. } => {
                range.as_device_ptr() + gdn_s_offs[gs] as u64
            }
        }
    }

    #[inline]
    pub fn gdn_conv_dptr(&self, gs: usize) -> CUdeviceptr {
        match &self.fixed {
            SlotFixedStorage::Direct { gdn_conv, .. } => gdn_conv[gs].as_device_ptr(),
            SlotFixedStorage::VmmLazy { range, gdn_conv_offs, .. } => {
                range.as_device_ptr() + gdn_conv_offs[gs] as u64
            }
        }
    }

    #[inline]
    pub fn ple_conv_dptr(&self, ps: usize) -> CUdeviceptr {
        match &self.fixed {
            SlotFixedStorage::Direct { ple_conv, .. } => ple_conv[ps].as_device_ptr(),
            SlotFixedStorage::VmmLazy { range, ple_conv_offs, .. } => {
                range.as_device_ptr() + ple_conv_offs[ps] as u64
            }
        }
    }

    #[inline]
    pub fn qsa_idx_raw_dptr(&self, qs: usize) -> CUdeviceptr {
        match &self.fixed {
            SlotFixedStorage::Direct { qsa_idx_raw, .. } => qsa_idx_raw[qs].as_device_ptr(),
            SlotFixedStorage::VmmLazy { range, qsa_idx_raw_offs, .. } => {
                range.as_device_ptr() + qsa_idx_raw_offs[qs] as u64
            }
        }
    }

    #[inline]
    pub fn is_fixed_mapped(&self) -> bool {
        match &self.fixed {
            SlotFixedStorage::Direct { .. } => true,
            SlotFixedStorage::VmmLazy { range, total_bytes, .. } => {
                range.mapped_bytes() >= *total_bytes
            }
        }
    }

    pub fn needed_fixed_vmm_chunks(&self) -> usize {
        match &self.fixed {
            SlotFixedStorage::Direct { .. } => 0,
            SlotFixedStorage::VmmLazy { range, total_bytes, .. } => {
                let gran = range.granularity();
                let want = total_bytes.div_ceil(gran).min(range.capacity_chunks());
                want.saturating_sub(range.mapped_chunks())
            }
        }
    }

    pub fn ensure_fixed_mapped(
        &mut self,
        ctx: &CudaContext,
        donor_chunks: &mut Vec<CudaVmmChunk>,
        stream: &CudaStream,
    ) -> Result<bool, String> {
        let SlotFixedStorage::VmmLazy {
            ref mut range,
            total_bytes,
            ..
        } = self.fixed
        else {
            return Ok(false);
        };
        let gran = range.granularity();
        let want = total_bytes.div_ceil(gran).min(range.capacity_chunks());
        if range.mapped_chunks() >= want {
            return Ok(false);
        }
        while range.mapped_chunks() < want {
            let ch = match donor_chunks.pop() {
                Some(c) => c,
                None => ctx.create_vmm_chunk(gran)?,
            };
            if let Err((_c, e)) = range.map_chunk(ch) {
                return Err(e);
            }
        }
        // SAFETY: range is fully mapped across total_bytes after map_chunk loop above.
        unsafe {
            stream.memset_d8_raw_async(range.as_device_ptr(), 0, total_bytes)?;
        }
        Ok(true)
    }

    pub fn unmap_fixed_vmm(&mut self) -> Result<Vec<CudaVmmChunk>, String> {
        let SlotFixedStorage::VmmLazy { ref mut range, .. } = self.fixed else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(range.mapped_chunks());
        while let Some(ch) = range.unmap_pop()? {
            out.push(ch);
        }
        Ok(out)
    }

    pub fn shrink_vmm_to(
        &mut self,
        keep_tokens: usize,
        unmap_fixed_if_zero: bool,
    ) -> Result<Vec<CudaVmmChunk>, String> {
        let mut out = self.qsa_kv.shrink_vmm_to(keep_tokens)?;
        out.extend(self.qsa_idx_pool.shrink_vmm_to(keep_tokens)?);
        if keep_tokens == 0 && unmap_fixed_if_zero {
            out.extend(self.unmap_fixed_vmm()?);
        }
        Ok(out)
    }

    pub fn reset(&mut self, stream: &CudaStream) -> Result<(), String> {
        match &self.fixed {
            SlotFixedStorage::Direct {
                gdn_s,
                gdn_conv,
                ple_conv,
                qsa_idx_raw,
            } => {
                for b in gdn_s {
                    b.memset_zero_async(0, b.bytes(), stream)?;
                }
                for b in gdn_conv {
                    b.memset_zero_async(0, b.bytes(), stream)?;
                }
                for b in ple_conv {
                    b.memset_zero_async(0, b.bytes(), stream)?;
                }
                for b in qsa_idx_raw {
                    b.memset_zero_async(0, b.bytes(), stream)?;
                }
            }
            SlotFixedStorage::VmmLazy {
                range, total_bytes, ..
            } => {
                if range.mapped_bytes() >= *total_bytes {
                    // SAFETY: range is mapped across total_bytes.
                    unsafe {
                        stream.memset_d8_raw_async(range.as_device_ptr(), 0, *total_bytes)?;
                    }
                }
            }
        }
        self.qsa_kv.reset(stream)?;
        self.seq_len = 0;
        self.mtp_seq_len = 0;
        self.token_history.clear();
        Ok(())
    }

    pub fn vram_bytes(&self) -> usize {
        let fixed_b = match &self.fixed {
            SlotFixedStorage::Direct {
                gdn_s,
                gdn_conv,
                ple_conv,
                qsa_idx_raw,
            } => {
                gdn_s.iter().map(CudaBuffer::bytes).sum::<usize>()
                    + gdn_conv.iter().map(CudaBuffer::bytes).sum::<usize>()
                    + ple_conv.iter().map(CudaBuffer::bytes).sum::<usize>()
                    + qsa_idx_raw.iter().map(CudaBuffer::bytes).sum::<usize>()
            }
            SlotFixedStorage::VmmLazy { range, .. } => range.mapped_bytes(),
        };
        fixed_b + self.qsa_kv.vram_bytes() + self.qsa_idx_pool.vram_bytes()
    }

    pub fn host_uva_bytes(&self) -> usize {
        self.qsa_kv.host_uva_bytes() + self.qsa_idx_pool.host_uva_bytes()
    }
}

#[derive(Clone)]
pub struct GdnCheckpoint {
    pub prefix_len: usize,
    pub prefix_hash: u64,
    pub token_history: Vec<i32>,
    pub gdn_s: Vec<Vec<u8>>,
    pub gdn_conv: Vec<Vec<u8>>,
    pub ple_conv: Vec<Vec<u8>>,
    pub qsa_idx_raw: Vec<Vec<u8>>,
    pub last_use_tick: u64,
}

impl GdnCheckpoint {
    pub fn bytes(&self) -> usize {
        let s: usize = self.gdn_s.iter().map(Vec::len).sum();
        let c: usize = self.gdn_conv.iter().map(Vec::len).sum();
        let p: usize = self.ple_conv.iter().map(Vec::len).sum();
        let r: usize = self.qsa_idx_raw.iter().map(Vec::len).sum();
        s + c + p + r + self.token_history.len() * 4
    }
}

pub struct GdnCheckpointPool {
    entries: BTreeMap<u64, GdnCheckpoint>,
    lru_order: BTreeMap<u64, u64>,
    tick: u64,
    total_bytes: usize,
    max_bytes: usize,
}

impl GdnCheckpointPool {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            entries: BTreeMap::new(),
            lru_order: BTreeMap::new(),
            tick: 0,
            total_bytes: 0,
            max_bytes,
        }
    }

    #[inline]
    pub fn hash_tokens(tokens: &[i32]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &tok in tokens {
            let b = tok.to_le_bytes();
            for byte in b {
                h ^= byte as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.lru_order.clear();
        self.total_bytes = 0;
    }

    fn evict_to_fit(&mut self, incoming_bytes: usize) {
        while self.total_bytes.saturating_add(incoming_bytes) > self.max_bytes {
            let Some((&oldest_tick, &key)) = self.lru_order.iter().next() else {
                break;
            };
            self.lru_order.remove(&oldest_tick);
            if let Some(old) = self.entries.remove(&key) {
                self.total_bytes = self.total_bytes.saturating_sub(old.bytes());
            }
        }
    }

    pub fn has_checkpoint(&self, tokens: &[i32]) -> bool {
        let prefix_hash = Self::hash_tokens(tokens);
        self.entries
            .get(&prefix_hash)
            .is_some_and(|cp| cp.prefix_len == tokens.len() && cp.token_history == tokens)
    }

    pub fn snapshot_from_slot(
        &mut self,
        slot: &Qwen4SlotState,
        stream: &CudaStream,
    ) -> Result<u64, String> {
        self.snapshot_from_slot_staged(slot, None, stream)
    }

    pub fn snapshot_from_slot_staged(
        &mut self,
        slot: &Qwen4SlotState,
        stage_buf: Option<&CudaBuffer>,
        stream: &CudaStream,
    ) -> Result<u64, String> {
        if !slot.is_fixed_mapped() {
            return Err("snapshot_from_slot called on unmapped idle slot".to_string());
        }
        let prefix_len = slot.seq_len;
        let prefix_hash =
            Self::hash_tokens(&slot.token_history[..prefix_len.min(slot.token_history.len())]);

        let mut gdn_s = Vec::with_capacity(slot.n_gdn);
        let mut gdn_conv = Vec::with_capacity(slot.n_gdn);
        let mut ple_conv = Vec::with_capacity(if slot.ple_conv_bytes > 0 { slot.n_ple } else { 0 });
        let mut qsa_idx_raw = Vec::with_capacity(slot.n_qsa);

        match &slot.fixed {
            SlotFixedStorage::Direct {
                gdn_s: gs_v,
                gdn_conv: gc_v,
                ple_conv: pc_v,
                qsa_idx_raw: qr_v,
            } => {
                for b in gs_v {
                    let mut v = vec![0u8; b.bytes()];
                    b.download_async(&mut v, stream)?;
                    gdn_s.push(v);
                }
                for b in gc_v {
                    let mut v = vec![0u8; b.bytes()];
                    b.download_async(&mut v, stream)?;
                    gdn_conv.push(v);
                }
                for b in pc_v {
                    let mut v = vec![0u8; b.bytes()];
                    b.download_async(&mut v, stream)?;
                    ple_conv.push(v);
                }
                for b in qr_v {
                    let mut v = vec![0u8; b.bytes()];
                    b.download_async(&mut v, stream)?;
                    qsa_idx_raw.push(v);
                }
                stream.synchronize()?;
            }
            SlotFixedStorage::VmmLazy { .. } => {
                let stage = stage_buf.ok_or_else(|| {
                    "snapshot_from_slot on VMM lazy slot requires staging buffer".to_string()
                })?;
                let dl_ptr = |dptr: CUdeviceptr, len: usize| -> Result<Vec<u8>, String> {
                    if len > stage.bytes() {
                        return Err(format!(
                            "checkpoint stage buffer {} < needed {len}",
                            stage.bytes()
                        ));
                    }
                    let mut v = vec![0u8; len];
                    stage.copy_from_dev_async(0, dptr, len, stream)?;
                    stage.download_at_async(0, &mut v, stream)?;
                    stream.synchronize()?;
                    Ok(v)
                };
                for gs in 0..slot.n_gdn {
                    gdn_s.push(dl_ptr(slot.gdn_s_dptr(gs), slot.gdn_s_bytes)?);
                }
                for gs in 0..slot.n_gdn {
                    gdn_conv.push(dl_ptr(slot.gdn_conv_dptr(gs), slot.gdn_conv_bytes)?);
                }
                if slot.ple_conv_bytes > 0 {
                    for ps in 0..slot.n_ple {
                        ple_conv.push(dl_ptr(slot.ple_conv_dptr(ps), slot.ple_conv_bytes)?);
                    }
                }
                for qs in 0..slot.n_qsa {
                    qsa_idx_raw.push(dl_ptr(slot.qsa_idx_raw_dptr(qs), slot.qsa_idx_raw_bytes)?);
                }
            }
        }

        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let cp = GdnCheckpoint {
            prefix_len,
            prefix_hash,
            token_history: slot.token_history[..prefix_len.min(slot.token_history.len())].to_vec(),
            gdn_s,
            gdn_conv,
            ple_conv,
            qsa_idx_raw,
            last_use_tick: tick,
        };
        let cp_bytes = cp.bytes();
        if let Some(prev) = self.entries.remove(&prefix_hash) {
            self.lru_order.remove(&prev.last_use_tick);
            self.total_bytes = self.total_bytes.saturating_sub(prev.bytes());
        }
        if cp_bytes <= self.max_bytes {
            self.evict_to_fit(cp_bytes);
            self.total_bytes = self.total_bytes.saturating_add(cp_bytes);
            self.lru_order.insert(tick, prefix_hash);
            self.entries.insert(prefix_hash, cp);
        }
        Ok(prefix_hash)
    }

    pub fn restore_to_slot(
        &mut self,
        slot: &mut Qwen4SlotState,
        tokens: &[i32],
        stream: &CudaStream,
    ) -> Result<bool, String> {
        let prefix_hash = Self::hash_tokens(tokens);
        let Some(cp) = self.entries.get_mut(&prefix_hash) else {
            return Ok(false);
        };
        if cp.prefix_len != tokens.len() || cp.token_history != tokens {
            return Ok(false);
        }
        let want_ple = if slot.ple_conv_bytes > 0 { slot.n_ple } else { 0 };
        if cp.gdn_s.len() != slot.n_gdn
            || cp.gdn_conv.len() != slot.n_gdn
            || cp.ple_conv.len() != want_ple
            || cp.qsa_idx_raw.len() != slot.n_qsa
        {
            return Err("GdnCheckpoint layout mismatch with target slot".to_string());
        }
        if !slot.is_fixed_mapped() {
            return Err("restore_to_slot called on unmapped idle slot".to_string());
        }

        for (gs, src) in cp.gdn_s.iter().enumerate() {
            // SAFETY: slot fixed state is mapped and sized >= src.len().
            unsafe {
                stream.copy_htod_raw_async(slot.gdn_s_dptr(gs), src.as_ptr(), src.len())?;
            }
        }
        for (gs, src) in cp.gdn_conv.iter().enumerate() {
            // SAFETY: slot fixed state is mapped and sized >= src.len().
            unsafe {
                stream.copy_htod_raw_async(slot.gdn_conv_dptr(gs), src.as_ptr(), src.len())?;
            }
        }
        for (ps, src) in cp.ple_conv.iter().enumerate() {
            // SAFETY: slot fixed state is mapped and sized >= src.len().
            unsafe {
                stream.copy_htod_raw_async(slot.ple_conv_dptr(ps), src.as_ptr(), src.len())?;
            }
        }
        for (qs, src) in cp.qsa_idx_raw.iter().enumerate() {
            // SAFETY: slot fixed state is mapped and sized >= src.len().
            unsafe {
                stream.copy_htod_raw_async(slot.qsa_idx_raw_dptr(qs), src.as_ptr(), src.len())?;
            }
        }
        stream.synchronize()?;

        slot.seq_len = cp.prefix_len;
        slot.mtp_seq_len = cp.prefix_len;
        slot.token_history.clear();
        slot.token_history.extend_from_slice(&cp.token_history);

        let old_tick = cp.last_use_tick;
        self.tick = self.tick.wrapping_add(1);
        cp.last_use_tick = self.tick;
        self.lru_order.remove(&old_tick);
        self.lru_order.insert(self.tick, prefix_hash);
        Ok(true)
    }
}

pub const SPEC_SHADOW_MAX_M: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GdnCommitLayerDesc {
    pub qkv_in_ptr: u64,
    pub conv_w_ptr: u64,
    pub conv_state_ptr: u64,
    pub beta_raw_ptr: u64,
    pub alpha_raw_ptr: u64,
    pub dt_bias_ptr: u64,
    pub ssm_a_ptr: u64,
    pub s_state_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PleCommitLayerDesc {
    pub normed_ptr: u64,
    pub hist_state_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct QsaCommitLayerDesc {
    pub k_idx_raw_ptr: u64,
    pub k_raw_ring_ptr: u64,
}

pub struct MtpSpecShadow {
    pub saved_mtp_h_flat: Option<CudaBuffer>,
    pub gdn_replay_qkv_in: Vec<CudaBuffer>,
    pub gdn_replay_beta_raw: Vec<CudaBuffer>,
    pub gdn_replay_alpha_raw: Vec<CudaBuffer>,
    pub ple_replay_normed: Vec<CudaBuffer>,
    pub qsa_replay_k_idx_raw: Vec<CudaBuffer>,
    pub res_hc_after: CudaBuffer,
    pub gdn_commit_descs: CudaBuffer,
    pub ple_commit_descs: CudaBuffer,
    pub qsa_commit_descs: CudaBuffer,
    pub commit_beta_all: CudaBuffer,
    pub commit_g_all: CudaBuffer,
    pub commit_descs_slot_id: Option<usize>,
    pub saved_seq_len: usize,
    pub saved_mtp_seq_len: usize,
    pub saved_tok_len: usize,
    pub verified_m: usize,
    pub recorded_replay: bool,
    pub needs_commit: bool,
    pub valid: bool,
}

impl MtpSpecShadow {
    pub fn alloc(ctx: &CudaContext, cfg: &Qwen4Config) -> Result<Self, String> {
        let n_gdn = cfg.n_gdn_trunk();
        let n_qsa = cfg.n_qsa_trunk();
        let n_ple = if cfg.ple_conv_history_len() > 0 {
            cfg.ple_layers.len()
        } else {
            0
        };
        let hc_dim = cfg.hc_dim();
        let conv_ch = cfg.gdn_conv_ch();
        let h_v = cfg.ssm_time_step_rank;
        let idx_k = cfg.indexer_key_length;

        let mut gdn_replay_qkv_in = Vec::with_capacity(n_gdn);
        let mut gdn_replay_beta_raw = Vec::with_capacity(n_gdn);
        let mut gdn_replay_alpha_raw = Vec::with_capacity(n_gdn);
        for _ in 0..n_gdn {
            gdn_replay_qkv_in.push(ctx.alloc_bytes(SPEC_SHADOW_MAX_M * conv_ch * 4)?);
            gdn_replay_beta_raw.push(ctx.alloc_bytes(SPEC_SHADOW_MAX_M * h_v * 4)?);
            gdn_replay_alpha_raw.push(ctx.alloc_bytes(SPEC_SHADOW_MAX_M * h_v * 4)?);
        }
        let mut ple_replay_normed = Vec::with_capacity(n_ple);
        for _ in 0..n_ple {
            ple_replay_normed.push(ctx.alloc_bytes(SPEC_SHADOW_MAX_M * hc_dim * 4)?);
        }
        let mut qsa_replay_k_idx_raw = Vec::with_capacity(n_qsa);
        for _ in 0..n_qsa {
            qsa_replay_k_idx_raw.push(ctx.alloc_bytes(SPEC_SHADOW_MAX_M * idx_k * 4)?);
        }
        let saved_mtp_h_flat = if cfg.has_mtp() {
            Some(ctx.alloc_bytes(hc_dim * 4)?)
        } else {
            None
        };
        let res_hc_after = ctx.alloc_bytes(SPEC_SHADOW_MAX_M * hc_dim * 4)?;
        let gdn_commit_descs =
            ctx.alloc_bytes(n_gdn.max(1) * core::mem::size_of::<GdnCommitLayerDesc>())?;
        let ple_commit_descs =
            ctx.alloc_bytes(n_ple.max(1) * core::mem::size_of::<PleCommitLayerDesc>())?;
        let qsa_commit_descs =
            ctx.alloc_bytes(n_qsa.max(1) * core::mem::size_of::<QsaCommitLayerDesc>())?;
        let commit_beta_all = ctx.alloc_bytes(n_gdn.max(1) * SPEC_SHADOW_MAX_M * h_v * 4)?;
        let commit_g_all = ctx.alloc_bytes(n_gdn.max(1) * SPEC_SHADOW_MAX_M * h_v * 4)?;

        Ok(Self {
            saved_mtp_h_flat,
            gdn_replay_qkv_in,
            gdn_replay_beta_raw,
            gdn_replay_alpha_raw,
            ple_replay_normed,
            qsa_replay_k_idx_raw,
            res_hc_after,
            gdn_commit_descs,
            ple_commit_descs,
            qsa_commit_descs,
            commit_beta_all,
            commit_g_all,
            commit_descs_slot_id: None,
            saved_seq_len: 0,
            saved_mtp_seq_len: 0,
            saved_tok_len: 0,
            verified_m: 0,
            recorded_replay: false,
            needs_commit: false,
            valid: false,
        })
    }

    pub fn capture(&mut self, slot: &Qwen4SlotState, _stream: &CudaStream) -> Result<(), String> {
        self.saved_seq_len = slot.seq_len;
        self.saved_mtp_seq_len = slot.mtp_seq_len;
        self.saved_tok_len = slot.token_history.len();
        self.verified_m = 0;
        self.recorded_replay = false;
        self.needs_commit = false;
        self.valid = true;
        Ok(())
    }

    pub fn restore(&mut self, slot: &mut Qwen4SlotState, _stream: &CudaStream) -> Result<(), String> {
        if !self.valid {
            return Err("MtpSpecShadow::restore called without active snapshot".to_string());
        }
        slot.seq_len = self.saved_seq_len;
        slot.mtp_seq_len = self.saved_mtp_seq_len;
        slot.token_history.truncate(self.saved_tok_len);
        self.verified_m = 0;
        self.recorded_replay = false;
        self.needs_commit = false;
        self.valid = false;
        Ok(())
    }

    pub fn vram_bytes(&self) -> usize {
        let rq: usize = self.gdn_replay_qkv_in.iter().map(CudaBuffer::bytes).sum();
        let rb: usize = self.gdn_replay_beta_raw.iter().map(CudaBuffer::bytes).sum();
        let ra: usize = self.gdn_replay_alpha_raw.iter().map(CudaBuffer::bytes).sum();
        let rp: usize = self.ple_replay_normed.iter().map(CudaBuffer::bytes).sum();
        let ri: usize = self.qsa_replay_k_idx_raw.iter().map(CudaBuffer::bytes).sum();
        let mh = self.saved_mtp_h_flat.as_ref().map_or(0, CudaBuffer::bytes);
        rq + rb
            + ra
            + rp
            + ri
            + mh
            + self.res_hc_after.bytes()
            + self.gdn_commit_descs.bytes()
            + self.ple_commit_descs.bytes()
            + self.qsa_commit_descs.bytes()
            + self.commit_beta_all.bytes()
            + self.commit_g_all.bytes()
    }
}
