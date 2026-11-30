use ti_cuda::{CudaBuffer, CudaContext, CudaStream};

pub const DSV41_RAW_LAYERS: usize = 40;
pub const DSV41_HEAD_DIM: usize = 512;
pub const DSV41_IDX_DIM: usize = 128;
pub const DSV41_COMP_STRIDE: usize = DSV41_HEAD_DIM + DSV41_IDX_DIM;
pub const DSV41_COMP_SRC_LAYERS: [usize; 4] = [2, 8, 14, 20];
pub const DSV41_R2_SLOTS: usize = 3;
pub const DSV41_MAX_SPEC_M: usize = 8;
pub const DSV41_SPEC_R2_STASH_BYTES: usize =
    DSV41_R2_SLOTS * 2 * DSV41_MAX_SPEC_M * DSV41_HEAD_DIM * 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecR2CommitAction {
    NoPending,
    KeepExisting,
    RestoreFromStash { row: usize },
}

pub fn plan_spec_r2_commit(
    start_pos: usize,
    stashed_nt: usize,
    new_seq_len: usize,
) -> Result<SpecR2CommitAction, String> {
    if new_seq_len < start_pos {
        return Err(format!(
            "commit_spec_kv: new_seq_len ({new_seq_len}) < start_pos ({start_pos})"
        ));
    }
    let committed = new_seq_len - start_pos;
    if committed > stashed_nt {
        return Err(format!(
            "commit_spec_kv: committed tokens ({committed}) exceeds stashed_nt ({stashed_nt})"
        ));
    }
    if (new_seq_len & 1) == 0 {
        Ok(SpecR2CommitAction::NoPending)
    } else if committed == 0 {
        Ok(SpecR2CommitAction::KeepExisting)
    } else {
        let row = (new_seq_len - 1) - start_pos;
        debug_assert!(row < stashed_nt);
        Ok(SpecR2CommitAction::RestoreFromStash { row })
    }
}

pub struct Dsv41KvCache {
    pub raw_ring_size: usize,
    pub max_comp_rows_r2: usize,
    pub max_comp_rows_r1: usize,
    pub raw_rings: Vec<CudaBuffer>,
    pub comp_caches: [CudaBuffer; 4],
    pub state_kv_r2: [CudaBuffer; 3],
    pub state_score_r2: [CudaBuffer; 3],
    pub spec_r2_kv: Vec<CudaBuffer>,
    pub spec_r2_score: Vec<CudaBuffer>,
    pub spec_r2_stashed_nt: usize,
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
            ctx.alloc_bytes(max_comp_rows_r2 * DSV41_COMP_STRIDE * 2)?,
            ctx.alloc_bytes(max_comp_rows_r2 * DSV41_COMP_STRIDE * 2)?,
            ctx.alloc_bytes(max_comp_rows_r2 * DSV41_COMP_STRIDE * 2)?,
            ctx.alloc_bytes(max_comp_rows_r1 * DSV41_COMP_STRIDE * 2)?,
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

        let spec_slot_bytes = DSV41_MAX_SPEC_M * DSV41_HEAD_DIM * 4;
        let mut spec_r2_kv = Vec::with_capacity(DSV41_R2_SLOTS);
        let mut spec_r2_score = Vec::with_capacity(DSV41_R2_SLOTS);
        for _ in 0..DSV41_R2_SLOTS {
            spec_r2_kv.push(ctx.alloc_bytes(spec_slot_bytes)?);
            spec_r2_score.push(ctx.alloc_bytes(spec_slot_bytes)?);
        }

        Ok(Self {
            raw_ring_size,
            max_comp_rows_r2,
            max_comp_rows_r1,
            raw_rings,
            comp_caches,
            state_kv_r2,
            state_score_r2,
            spec_r2_kv,
            spec_r2_score,
            spec_r2_stashed_nt: 0,
            seq_len: 0,
        })
    }

    pub fn reset(&mut self, stream: &CudaStream) -> Result<(), String> {
        self.seq_len = 0;
        self.spec_r2_stashed_nt = 0;
        for b in &self.state_kv_r2 {
            b.memset_zero_async(0, b.bytes(), stream)?;
        }
        for b in &self.state_score_r2 {
            b.memset_zero_async(0, b.bytes(), stream)?;
        }
        for b in &self.spec_r2_kv {
            b.memset_zero_async(0, b.bytes(), stream)?;
        }
        for b in &self.spec_r2_score {
            b.memset_zero_async(0, b.bytes(), stream)?;
        }
        Ok(())
    }

    pub fn stash_r2_candidates(
        &mut self,
        kv_slot: usize,
        comp_kv_ptr: u64,
        comp_score_ptr: u64,
        nt: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if kv_slot >= DSV41_R2_SLOTS {
            return Err(format!(
                "stash_r2_candidates: kv_slot ({kv_slot}) out of range 0..{DSV41_R2_SLOTS}"
            ));
        }
        if nt == 0 || nt > DSV41_MAX_SPEC_M {
            return Err(format!(
                "stash_r2_candidates: nt ({nt}) must be in 1..={DSV41_MAX_SPEC_M}"
            ));
        }
        let nbytes = nt * DSV41_HEAD_DIM * 4;
        self.spec_r2_kv[kv_slot].copy_from_dev_async(0, comp_kv_ptr, nbytes, stream)?;
        self.spec_r2_score[kv_slot].copy_from_dev_async(0, comp_score_ptr, nbytes, stream)?;
        self.spec_r2_stashed_nt = nt;
        Ok(())
    }

    pub fn commit_spec_kv(
        &mut self,
        start_pos: usize,
        new_seq_len: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let action = plan_spec_r2_commit(start_pos, self.spec_r2_stashed_nt, new_seq_len)?;
        if let SpecR2CommitAction::RestoreFromStash { row } = action {
            let row_bytes = DSV41_HEAD_DIM * 4;
            let src_off = (row * row_bytes) as u64;
            for slot in 0..DSV41_R2_SLOTS {
                self.state_kv_r2[slot].copy_from_dev_async(
                    0,
                    self.spec_r2_kv[slot].as_device_ptr() + src_off,
                    row_bytes,
                    stream,
                )?;
                self.state_score_r2[slot].copy_from_dev_async(
                    0,
                    self.spec_r2_score[slot].as_device_ptr() + src_off,
                    row_bytes,
                    stream,
                )?;
            }
        }
        self.seq_len = new_seq_len;
        self.spec_r2_stashed_nt = 0;
        Ok(())
    }

    #[inline]
    pub fn is_spec_verify_safe(
        &self,
        start_pos: usize,
        nt: usize,
        sliding_window: usize,
    ) -> bool {
        nt > 0
            && nt <= DSV41_MAX_SPEC_M
            && start_pos + nt <= self.max_comp_rows_r1
            && (start_pos + nt) / 2 <= self.max_comp_rows_r2
            && self.raw_ring_size >= sliding_window + nt + 1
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
        let st: usize = self
            .state_kv_r2
            .iter()
            .chain(self.state_score_r2.iter())
            .chain(self.spec_r2_kv.iter())
            .chain(self.spec_r2_score.iter())
            .map(|b| b.bytes())
            .sum();
        raw + comp + st
    }
}
