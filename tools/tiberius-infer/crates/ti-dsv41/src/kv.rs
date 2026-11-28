//! GPU KV caches for `DeepSeek-V4.1-Flash` (`raw` SWA ring + `ratio=2`/`ratio=1` compressed caches).

use ti_cuda::{CudaBuffer, CudaContext, CudaStream};

pub const DSV41_RAW_LAYERS: usize = 40;
pub const DSV41_HEAD_DIM: usize = 512;
pub const DSV41_IDX_DIM: usize = 128;
pub const DSV41_COMP_STRIDE: usize = DSV41_HEAD_DIM + DSV41_IDX_DIM; // 640 FP16 per row
pub const DSV41_COMP_SRC_LAYERS: [usize; 4] = [2, 8, 14, 20];

pub struct Dsv41KvCache {
    pub raw_ring_size: usize,
    pub max_comp_rows_r2: usize,
    pub max_comp_rows_r1: usize,
    pub raw_rings: Vec<CudaBuffer>,         // [40] each [raw_ring_size * 512] f16
    pub comp_caches: [CudaBuffer; 4],       // [2, 8, 14, 20] each [max_comp_rows * 640] f16
    pub state_kv_r2: [CudaBuffer; 3],       // [2, 8, 14] each [2 * 512] f32 (pending pair state)
    pub state_score_r2: [CudaBuffer; 3],    // [2, 8, 14] each [2 * 512] f32
    pub seq_len: usize,
}

impl Dsv41KvCache {
    pub fn new(ctx: &CudaContext, max_ctx: usize, raw_ring_size: usize) -> Result<Self, String> {
        let mut raw_rings = Vec::with_capacity(DSV41_RAW_LAYERS);
        let ring_bytes = raw_ring_size * DSV41_HEAD_DIM * 2;
        for _ in 0..DSV41_RAW_LAYERS {
            raw_rings.push(ctx.alloc_bytes(ring_bytes)?);
        }

        let max_comp_rows_r2 = (max_ctx / 2).max(64);
        let max_comp_rows_r1 = max_ctx.max(64);
        let comp_caches = [
            ctx.alloc_bytes(max_comp_rows_r2 * DSV41_COMP_STRIDE * 2)?, // layer 2
            ctx.alloc_bytes(max_comp_rows_r2 * DSV41_COMP_STRIDE * 2)?, // layer 8
            ctx.alloc_bytes(max_comp_rows_r2 * DSV41_COMP_STRIDE * 2)?, // layer 14
            ctx.alloc_bytes(max_comp_rows_r1 * DSV41_COMP_STRIDE * 2)?, // layer 20
        ];

        let st_bytes = 2 * DSV41_HEAD_DIM * 4;
        let state_kv_r2 = [
            ctx.alloc_bytes(st_bytes)?,
            ctx.alloc_bytes(st_bytes)?,
            ctx.alloc_bytes(st_bytes)?,
        ];
        let state_score_r2 = [
            ctx.alloc_bytes(st_bytes)?,
            ctx.alloc_bytes(st_bytes)?,
            ctx.alloc_bytes(st_bytes)?,
        ];

        Ok(Self {
            raw_ring_size,
            max_comp_rows_r2,
            max_comp_rows_r1,
            raw_rings,
            comp_caches,
            state_kv_r2,
            state_score_r2,
            seq_len: 0,
        })
    }

    pub fn reset(&mut self, stream: &CudaStream) -> Result<(), String> {
        self.seq_len = 0;
        for b in &self.state_kv_r2 {
            b.memset_zero_async(0, b.bytes(), stream)?;
        }
        for b in &self.state_score_r2 {
            b.memset_zero_async(0, b.bytes(), stream)?;
        }
        Ok(())
    }

    #[inline]
    pub fn comp_slot_for_src_layer(src_layer: usize) -> Option<usize> {
        match src_layer {
            2 => Some(0),
            8 => Some(1),
            14 => Some(2),
            20 => Some(3),
            _ => None,
        }
    }

    pub fn total_vram_bytes(&self) -> usize {
        let raw: usize = self.raw_rings.iter().map(|b| b.bytes()).sum();
        let comp: usize = self.comp_caches.iter().map(|b| b.bytes()).sum();
        let st: usize = self.state_kv_r2.iter().chain(self.state_score_r2.iter()).map(|b| b.bytes()).sum();
        raw + comp + st
    }
}
