//! GPU KV caches for `DeepSeek-V4.1-Flash` (`raw` SWA ring + `ratio=2`/`ratio=1` compressed caches)
//! and Phase S0 `96 KiB` lossless speculative-verification `r=2` stash/rollback.

use ti_cuda::{CudaBuffer, CudaContext, CudaStream};

pub const DSV41_RAW_LAYERS: usize = 40;
pub const DSV41_HEAD_DIM: usize = 512;
pub const DSV41_IDX_DIM: usize = 128;
pub const DSV41_COMP_STRIDE: usize = DSV41_HEAD_DIM + DSV41_IDX_DIM; // 640 FP16 per row
pub const DSV41_COMP_SRC_LAYERS: [usize; 4] = [2, 8, 14, 20];
pub const DSV41_R2_SLOTS: usize = 3; // layers 2, 8, 14
pub const DSV41_MAX_SPEC_M: usize = 8; // 1 anchor + up to 7 draft tokens
pub const DSV41_SPEC_R2_STASH_BYTES: usize =
    DSV41_R2_SLOTS * 2 * DSV41_MAX_SPEC_M * DSV41_HEAD_DIM * 4; // 96 KiB total VRAM

/// Exact `r=2` pending-pair state update needed when committing a speculative verify chunk
/// that began at `start_pos` with `nt` verified tokens and accepted up to `new_seq_len`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecR2CommitAction {
    /// `new_seq_len` is even: no pending unpaired token exists; next step will not read `state_*_r2`.
    NoPending,
    /// `new_seq_len == start_pos` and `start_pos` is odd: full rollback before anchor; keep prior pending state.
    KeepExisting,
    /// `new_seq_len > start_pos` and `new_seq_len` is odd: copy stashed candidate row `row = (new_seq_len - 1) - start_pos`
    /// into `state_{kv,score}_r2[slot][0]` for every `r=2` slot (`2, 8, 14`).
    RestoreFromStash { row: usize },
}

/// Compute the bit-exact `r=2` commit action across all 4 `(start_pos parity, new_seq_len parity)` cases.
///
/// Matches `k_compress_r2_finish` (`dsv41_sm75.cu`): when a chunk starts at an odd position `p`,
/// `(p - 1) & 1 == 0`, so the kernel reads the pending even token `p - 1` from `state_*_r2[slot][0]`.
/// When a chunk starts at an even position, `t0 = 2 * out_idx >= 0` always reads from `chunk_*` and
/// never reads `state_*_r2`.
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
    pub raw_rings: Vec<CudaBuffer>,         // [40] each [raw_ring_size * 512] f16
    pub comp_caches: [CudaBuffer; 4],       // [2, 8, 14, 20] each [max_comp_rows * 640] f16
    pub state_kv_r2: [CudaBuffer; 3],       // [2, 8, 14] each [2 * 512] f32 (pending pair state)
    pub state_score_r2: [CudaBuffer; 3],    // [2, 8, 14] each [2 * 512] f32
    pub spec_r2_kv: Vec<CudaBuffer>,        // [3] each [MAX_SPEC_M * 512] f32 (48 KiB)
    pub spec_r2_score: Vec<CudaBuffer>,     // [3] each [MAX_SPEC_M * 512] f32 (48 KiB)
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

    /// Stash all `nt <= DSV41_MAX_SPEC_M` uncompressed `r=2` KV + score candidate rows during a
    /// speculative-verify pass at `kv_slot in 0..3` (layers `2, 8, 14`), preserving every even
    /// candidate row before later layers overwrite the shared `comp_kv` / `comp_score` scratch buffers.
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

    /// Losslessly finalize KV state after verifying `M` tokens starting at `start_pos` and accepting
    /// tokens up to `new_seq_len` (handling all 4 even/odd parity combinations of `start_pos` and
    /// `new_seq_len` across `r=2` CSA, `r=1` HCA, and raw SWA rings).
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

    /// Check whether verifying `nt` tokens starting at `start_pos` is guaranteed not to wrap
    /// `raw_rings` over any live `sliding_window` slot or overflow `comp_caches`.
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure-Rust CPU mirror of `k_compress_r2_finish` + `Dsv41KvCache` (`raw_ring`, `comp_caches`
    /// `r=2` & `r=1`, `state_{kv,score}_r2`, and `spec_r2_{kv,score}`) to verify bit-exact parity
    /// across all 4 even/odd parity combinations against serial `M=1` decoding.
    struct MockKvModel {
        raw_ring_size: usize,
        sliding_window: usize,
        raw_ring: Vec<f32>,          // [raw_ring_size * dim]
        comp_r2: Vec<Vec<f32>>,      // [max_r2][dim]
        comp_r1: Vec<Vec<f32>>,      // [max_r1][dim]
        state_kv: [Vec<f32>; 2],     // [2][dim]
        state_score: [Vec<f32>; 2],  // [2][dim]
        stash_kv: Vec<Vec<f32>>,     // [MAX_SPEC_M][dim]
        stash_score: Vec<Vec<f32>>,  // [MAX_SPEC_M][dim]
        stashed_nt: usize,
        seq_len: usize,
        dim: usize,
    }

    impl MockKvModel {
        fn new(max_ctx: usize, raw_ring_size: usize, sliding_window: usize, dim: usize) -> Self {
            Self {
                raw_ring_size,
                sliding_window,
                raw_ring: vec![0.0; raw_ring_size * dim],
                comp_r2: vec![vec![0.0; dim]; max_ctx / 2 + 8],
                comp_r1: vec![vec![0.0; dim]; max_ctx + 8],
                state_kv: [vec![0.0; dim], vec![0.0; dim]],
                state_score: [vec![0.0; dim], vec![0.0; dim]],
                stash_kv: vec![vec![0.0; dim]; DSV41_MAX_SPEC_M],
                stash_score: vec![vec![0.0; dim]; DSV41_MAX_SPEC_M],
                stashed_nt: 0,
                seq_len: 0,
                dim,
            }
        }

        fn synth_tok(token_id: i32, pos: usize, dim: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            let mut raw = vec![0.0f32; dim];
            let mut kv = vec![0.0f32; dim];
            let mut sc = vec![0.0f32; dim];
            for d in 0..dim {
                let x = (token_id as f32 * 0.137) + (pos as f32 * 0.031) + (d as f32 * 0.19);
                raw[d] = x.sin();
                kv[d] = (x * 1.13).cos();
                sc[d] = (x * 0.71).sin() * 1.5;
            }
            (raw, kv, sc)
        }

        fn compress_pair(kv0: &[f32], sc0: &[f32], kv1: &[f32], sc1: &[f32]) -> Vec<f32> {
            let dim = kv0.len();
            let mut out = vec![0.0f32; dim];
            let mut ss = 0.0f32;
            for d in 0..dim {
                let mx = sc0[d].max(sc1[d]);
                let e0 = (sc0[d] - mx).exp();
                let e1 = (sc1[d] - mx).exp();
                let inv = 1.0f32 / (e0 + e1);
                let v = kv0[d] * (e0 * inv) + kv1[d] * (e1 * inv);
                out[d] = v;
                ss += v * v;
            }
            let scale = 1.0f32 / (ss / dim as f32 + 1e-6f32).sqrt();
            for v in &mut out {
                *v *= scale;
            }
            out
        }

        /// Mirrors `forward_chunk` (`spec_stash=true` skips end-of-chunk `state_*_r2` overwrite
        /// and stashes candidates into `stash_{kv,score}`).
        fn forward_chunk(&mut self, tokens: &[i32], spec_stash: bool) {
            let start_pos = self.seq_len;
            let nt = tokens.len();
            let mut chunk_kv = Vec::with_capacity(nt);
            let mut chunk_sc = Vec::with_capacity(nt);
            for (t, &tid) in tokens.iter().enumerate() {
                let pos = start_pos + t;
                let (raw, kv, sc) = Self::synth_tok(tid, pos, self.dim);
                let slot = pos % self.raw_ring_size;
                self.raw_ring[slot * self.dim..(slot + 1) * self.dim].copy_from_slice(&raw);
                self.comp_r1[pos].copy_from_slice(&kv);
                chunk_kv.push(kv);
                chunk_sc.push(sc);
            }

            let start_blocks = start_pos / 2;
            let end_blocks = (start_pos + nt) / 2;
            let n_out = end_blocks - start_blocks;
            for out_idx in 0..n_out {
                let t1 = if start_pos % 2 == 0 {
                    2 * out_idx + 1
                } else {
                    2 * out_idx
                };
                assert!(t1 < nt);
                let t0 = t1 as isize - 1;
                let (kv0, sc0): (&[f32], &[f32]) = if t0 >= 0 {
                    (&chunk_kv[t0 as usize], &chunk_sc[t0 as usize])
                } else {
                    let sidx = (start_pos - 1) & 1;
                    (&self.state_kv[sidx], &self.state_score[sidx])
                };
                self.comp_r2[start_blocks + out_idx] =
                    Self::compress_pair(kv0, sc0, &chunk_kv[t1], &chunk_sc[t1]);
            }

            if spec_stash {
                assert!(nt <= DSV41_MAX_SPEC_M);
                for t in 0..nt {
                    self.stash_kv[t].copy_from_slice(&chunk_kv[t]);
                    self.stash_score[t].copy_from_slice(&chunk_sc[t]);
                }
                self.stashed_nt = nt;
            } else if (start_pos + nt) % 2 == 1 {
                self.state_kv[0].copy_from_slice(&chunk_kv[nt - 1]);
                self.state_score[0].copy_from_slice(&chunk_sc[nt - 1]);
            }

            self.seq_len = start_pos + nt;
        }

        fn commit_spec_kv(&mut self, start_pos: usize, new_seq_len: usize) {
            let act = plan_spec_r2_commit(start_pos, self.stashed_nt, new_seq_len).unwrap();
            if let SpecR2CommitAction::RestoreFromStash { row } = act {
                self.state_kv[0].copy_from_slice(&self.stash_kv[row]);
                self.state_score[0].copy_from_slice(&self.stash_score[row]);
            }
            self.seq_len = new_seq_len;
            self.stashed_nt = 0;
        }

        fn assert_live_state_matches(&self, oracle: &Self) {
            assert_eq!(self.seq_len, oracle.seq_len);
            let live_start = self.seq_len.saturating_sub(self.sliding_window);
            for p in live_start..self.seq_len {
                let slot = p % self.raw_ring_size;
                assert_eq!(
                    &self.raw_ring[slot * self.dim..(slot + 1) * self.dim],
                    &oracle.raw_ring[slot * self.dim..(slot + 1) * self.dim],
                    "raw SWA ring mismatch at live pos {p}"
                );
            }
            for b in 0..(self.seq_len / 2) {
                assert_eq!(
                    self.comp_r2[b], oracle.comp_r2[b],
                    "r=2 compressed cache mismatch at block {b} (seq_len={})",
                    self.seq_len
                );
            }
            for p in 0..self.seq_len {
                assert_eq!(
                    self.comp_r1[p], oracle.comp_r1[p],
                    "r=1 compressed cache mismatch at pos {p}"
                );
            }
            if (self.seq_len & 1) == 1 {
                assert_eq!(self.state_kv[0], oracle.state_kv[0], "odd pending kv mismatch");
                assert_eq!(
                    self.state_score[0], oracle.state_score[0],
                    "odd pending score mismatch"
                );
            }
        }
    }

    #[test]
    fn spec_r2_stash_vram_budget_is_exactly_96_kib() {
        assert_eq!(DSV41_SPEC_R2_STASH_BYTES, 96 * 1024);
    }

    #[test]
    fn plan_spec_r2_commit_handles_all_four_parity_combinations_and_bounds() {
        // Case 1: start_pos EVEN, new_seq_len EVEN
        assert_eq!(plan_spec_r2_commit(10, 4, 12).unwrap(), SpecR2CommitAction::NoPending);
        assert_eq!(plan_spec_r2_commit(10, 4, 14).unwrap(), SpecR2CommitAction::NoPending);
        assert_eq!(plan_spec_r2_commit(10, 4, 10).unwrap(), SpecR2CommitAction::NoPending);

        // Case 2: start_pos EVEN, new_seq_len ODD -> row = (new_seq_len - 1) - start_pos
        assert_eq!(
            plan_spec_r2_commit(10, 4, 11).unwrap(),
            SpecR2CommitAction::RestoreFromStash { row: 0 }
        );
        assert_eq!(
            plan_spec_r2_commit(10, 4, 13).unwrap(),
            SpecR2CommitAction::RestoreFromStash { row: 2 }
        );

        // Case 3: start_pos ODD, new_seq_len EVEN
        assert_eq!(plan_spec_r2_commit(11, 4, 12).unwrap(), SpecR2CommitAction::NoPending);
        assert_eq!(plan_spec_r2_commit(11, 4, 14).unwrap(), SpecR2CommitAction::NoPending);

        // Case 4: start_pos ODD, new_seq_len ODD -> row = (new_seq_len - 1) - start_pos
        assert_eq!(
            plan_spec_r2_commit(11, 4, 13).unwrap(),
            SpecR2CommitAction::RestoreFromStash { row: 1 }
        );
        assert_eq!(
            plan_spec_r2_commit(11, 4, 15).unwrap(),
            SpecR2CommitAction::RestoreFromStash { row: 3 }
        );
        // Full rollback to odd start_pos keeps prior state_kv_r2[0]
        assert_eq!(plan_spec_r2_commit(11, 4, 11).unwrap(), SpecR2CommitAction::KeepExisting);

        // Error bounds
        assert!(plan_spec_r2_commit(10, 4, 9).is_err());
        assert!(plan_spec_r2_commit(10, 4, 15).is_err());
    }

    #[test]
    fn exhaustive_all_four_parities_and_long_rollout_match_serial_m1_bit_exact() {
        let dim = 16;
        let swa = 128;
        let ring_sz = swa + 256 + 32; // matches runtime.rs:797 (416)

        // 1. Exhaustive single-step verification over start_pos even/odd x nt in 1..=8 x accepted in 0..=nt
        for start_pos in [0usize, 1, 2, 3, 126, 127, 415, 416, 417] {
            for nt in 1..=DSV41_MAX_SPEC_M {
                for accepted in 0..=nt {
                    let mut oracle = MockKvModel::new(1024, ring_sz, swa, dim);
                    let mut spec = MockKvModel::new(1024, ring_sz, swa, dim);
                    // Prefill exact prefix 0..start_pos
                    for p in 0..start_pos {
                        let tok = (p as i32 * 7 + 3) % 1000;
                        oracle.forward_chunk(&[tok], false);
                        spec.forward_chunk(&[tok], false);
                    }
                    // Build candidate batch: first `accepted` match true tokens, remaining are bogus drafts
                    let mut verify_toks = Vec::with_capacity(nt);
                    for i in 0..nt {
                        if i < accepted {
                            verify_toks.push(((start_pos + i) as i32 * 11 + 5) % 1000);
                        } else {
                            verify_toks.push(99_000 + i as i32); // rejected draft garbage
                        }
                    }
                    spec.forward_chunk(&verify_toks, true);
                    spec.commit_spec_kv(start_pos, start_pos + accepted);

                    for &tok in &verify_toks[..accepted] {
                        oracle.forward_chunk(&[tok], false);
                    }
                    spec.assert_live_state_matches(&oracle);

                    // Advance 3 more normal M=1 tokens after rollback to prove pending r=2 state
                    // produces bit-exact future compressed pairs!
                    for extra in 0..3 {
                        let next_tok = 500 + extra * 13;
                        oracle.forward_chunk(&[next_tok], false);
                        spec.forward_chunk(&[next_tok], false);
                        spec.assert_live_state_matches(&oracle);
                    }
                }
            }
        }

        // 2. 512-token randomized multi-step speculative rollout (wrapping SWA ring > 1x)
        let mut oracle = MockKvModel::new(1024, ring_sz, swa, dim);
        let mut spec = MockKvModel::new(1024, ring_sz, swa, dim);
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let next_u = |s: &mut u64| -> usize {
            *s ^= *s >> 12;
            *s ^= *s << 25;
            *s ^= *s >> 27;
            s.wrapping_mul(0x2545_F491_4F6C_DD1D) as usize
        };
        while oracle.seq_len < 512 {
            let start_pos = spec.seq_len;
            let k = (next_u(&mut rng) % 7) + 1; // draft 1..=7
            let m = (1 + k).min(512 - start_pos).min(DSV41_MAX_SPEC_M);
            let accept_n = 1 + (next_u(&mut rng) % m); // 1..=m (anchor + 0..=k drafts)
            let mut batch = Vec::with_capacity(m);
            for i in 0..m {
                if i < accept_n {
                    batch.push((next_u(&mut rng) % 129_280) as i32);
                } else {
                    batch.push(120_000 + i as i32);
                }
            }
            spec.forward_chunk(&batch, true);
            spec.commit_spec_kv(start_pos, start_pos + accept_n);
            for &tok in &batch[..accept_n] {
                oracle.forward_chunk(&[tok], false);
            }
            spec.assert_live_state_matches(&oracle);
        }
    }
}
