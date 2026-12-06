use std::cell::Cell;
use std::ffi::c_void;
use std::time::Instant;

thread_local! {
    static HY4_SCHED_CORE_PINNED: Cell<bool> = Cell::new(false);
}

use ti_cpu::{HY4_D, HY4_E, HY4_TOPK};
use ti_engram::{engram_hash, engram_hash_batch, ENGRAM_COLS, ENGRAM_ROW_BYTES};
use ti_format::WeightFormat;
use ti_kv::{SeqKvState, KV_BLOCK_SIZE};
use ti_sched::{
    compact_row_covers_top_p, compute_target_probs, BatchedSpecDraftReq, DraftCandidate, LogitRow,
    SamplingParams, COMPACT_LOGITS_DEFAULT_CAP, VERIFY_COST_MAX_M,
};

use crate::dfly2::{
    dfly_should_accept_conf, DflyLoopCtrl, DflyLoopOut, DflyPreDraftAction, DFLY_BMAX, DFLY_HIDDEN,
    DFLY_KMAX, DFLY_LOOP_OUT_GREEDY_BYTES, DFLY_MASK_ID, DFLY_MLP_INTER, DFLY_NH, DFLY_NUM_LAYERS,
    DFLY_Q_LORA, DFLY_SUFFIX_MIN_MATCH_LEN, DFLY_TARGET_KV_LAYERS, DFLY_TOPN_CANDS,
    DFLY_WAVE10_CONT_CONF_SCALE,
};
use crate::fast_moe::fetch_engram_raw_parallel;
use crate::profile::StepProfile;
use crate::weights::weight_fmt_to_sk;

use super::prefill::is_soa8_eligible;
use super::telemetry::{classify_step_tokens, Hy4PhaseTelemetry};
use super::{
    choose_hy4_prefill_pcie_take, BatchTokenStep, DecodeGraphSet, DflyGraphSet, Hy4GpuRuntime,
    PreparedLinearInput, ATTN_SUBCHUNK, MAX_GPU_MOE_TASKS, MAX_LOGIT_ROWS,
    PREFILL_D2D_MAX_SWAPS_PER_LAYER, PREFILL_PCIE_MIN_CNT, SPARSE_PREFILL_MIN_POS,
};

enum StepBatchOut {
    Full(Vec<f32>),
    Compact(Vec<LogitRow>),
}

impl Hy4GpuRuntime {
    #[inline]
    fn has_engram_layer(&self, l_idx: usize) -> bool {
        self.engram.is_some()
            && self
                .engram_layer_map
                .get(l_idx)
                .is_some_and(Option::is_some)
    }

    fn upload_block_tables_dirty(
        &mut self,
        rows: &[&[u32]],
        max_blocks: usize,
    ) -> Result<usize, String> {
        let bt_rows = rows.len();
        assert!(
            bt_rows <= self.bt_cap_rows,
            "bt_rows {bt_rows} exceeds bt_cap_rows {}",
            self.bt_cap_rows
        );
        let mut uploaded_bytes = 0usize;
        // SAFETY: pinned staging buffer h_block_tables holds bt_cap_rows * max_blocks i32 elements.
        let bt_s = unsafe {
            core::slice::from_raw_parts_mut(
                self.h_block_tables.as_mut_ptr() as *mut i32,
                bt_rows * max_blocks,
            )
        };
        for (i, row) in rows.iter().enumerate() {
            let bt_len = row.len().min(max_blocks);
            let cur = &row[..bt_len];
            let shadow = &mut self.bt_shadow[i];
            if shadow.as_slice() == cur {
                continue;
            }
            let old_len = shadow.len();
            if old_len > bt_len && shadow[..bt_len] == *cur {
                shadow.truncate(bt_len);
                continue;
            }
            let row_base = i * max_blocks;
            if old_len < bt_len && shadow.as_slice() == &cur[..old_len] {
                for bi in old_len..bt_len {
                    bt_s[row_base + bi] = cur[bi] as i32;
                }
                self.d_block_tables.upload_at_async(
                    (row_base + old_len) * 4,
                    &bt_s[row_base + old_len..row_base + bt_len],
                    &self.stream,
                )?;
                shadow.extend_from_slice(&cur[old_len..]);
                uploaded_bytes += (bt_len - old_len) * 4;
            } else {
                if bt_len > 0 {
                    for (bi, &bid) in cur.iter().enumerate() {
                        bt_s[row_base + bi] = bid as i32;
                    }
                    self.d_block_tables.upload_at_async(
                        row_base * 4,
                        &bt_s[row_base..row_base + bt_len],
                        &self.stream,
                    )?;
                    uploaded_bytes += bt_len * 4;
                }
                shadow.clear();
                shadow.extend_from_slice(cur);
            }
        }
        Ok(uploaded_bytes)
    }

    fn sync_dfly_top_g_accepted(
        &mut self,
        ring: usize,
        accepted_row: usize,
        new_len: usize,
    ) -> Result<(), String> {
        if !self.gpu_indexer_enabled || self.dfly.is_none() || ring >= self.dfly_top_g_pos.len() {
            return Ok(());
        }
        let idx_topk = self.cfg().index_topk as i32;
        let pos_i = new_len as i32 - 1;
        if !self.last_step_had_dfly_top_g || accepted_row >= MAX_LOGIT_ROWS || pos_i < idx_topk {
            if pos_i < idx_topk || self.dfly_top_g_pos[ring] >= new_len as i32 {
                self.dfly_top_g_pos[ring] = -1;
            }
            return Ok(());
        }
        let copy_bytes = self.dfly_top_g_stride * 4;
        for d in 0..DFLY_NUM_LAYERS {
            let src_ptr = self.d_dfly_top_g_step.as_device_ptr()
                + ((d * MAX_LOGIT_ROWS + accepted_row) * copy_bytes) as u64;
            let dst_off = (ring * DFLY_NUM_LAYERS + d) * copy_bytes;
            self.d_dfly_top_g
                .copy_from_dev_async(dst_off, src_ptr, copy_bytes, &self.stream)?;
        }
        self.dfly_top_g_pos[ring] = pos_i;
        Ok(())
    }

    fn stage_dfly_active_top_g(&mut self, rings: &[usize]) -> Result<bool, String> {
        if !self.gpu_indexer_enabled || rings.is_empty() {
            return Ok(false);
        }
        let n = rings.len().min(4);
        let idx_topk = self.cfg().index_topk as i32;
        let mut any_sparse = false;
        let mut cur_pos = [-1i32; 4];
        for (ri, &ring) in rings[..n].iter().enumerate() {
            let p = self.dfly_top_g_pos.get(ring).copied().unwrap_or(-1);
            if p >= idx_topk {
                cur_pos[ri] = p;
                any_sparse = true;
            }
        }
        if !any_sparse {
            return Ok(false);
        }
        // SAFETY: pinned staging buffer h_dfly_active_top_g_pos holds 64 bytes (16 i32s: 0..4 active, 4..8 GPU shadow).
        let buf = unsafe {
            core::slice::from_raw_parts_mut(self.h_dfly_active_top_g_pos.as_mut_ptr() as *mut i32, 8)
        };
        let mut pos_dirty = false;
        for ri in 0..n {
            if buf[4 + ri] != cur_pos[ri] {
                buf[ri] = cur_pos[ri];
                buf[4 + ri] = cur_pos[ri];
                pos_dirty = true;
            }
        }
        if pos_dirty {
            self.d_dfly_active_top_g_pos
                .upload_async(&buf[..n], &self.stream)?;
        }
        let copy_bytes = self.dfly_top_g_stride * 4;
        for (ri, &ring) in rings[..n].iter().enumerate() {
            if cur_pos[ri] >= idx_topk && ring < self.dfly_top_g_pos.len() {
                for d in 0..DFLY_NUM_LAYERS {
                    let src_ptr = self.d_dfly_top_g.as_device_ptr()
                        + ((ring * DFLY_NUM_LAYERS + d) * copy_bytes) as u64;
                    let dst_off = (d * 4 + ri) * copy_bytes;
                    self.d_dfly_active_top_g.copy_from_dev_async(
                        dst_off,
                        src_ptr,
                        copy_bytes,
                        &self.stream,
                    )?;
                }
            }
        }
        Ok(true)
    }

    fn stage_embed_tokens(
        &mut self,
        tokens: &[i32],
        host_slot_base: usize,
    ) -> Result<usize, String> {
        let m = tokens.len();
        if m == 0 {
            return Ok(0);
        }
        if let (Some(ref table), Some(ref mut stage)) =
            (&self.embed_host_table, &mut self.h_embed_stage)
        {
            let row_b = self.embed_row_bytes;
            let vocab = self.weights.manifest.config.vocab;
            let byte_off = host_slot_base
                .checked_mul(row_b)
                .ok_or_else(|| "embed stage offset overflow".to_string())?;
            let byte_len = m
                .checked_mul(row_b)
                .ok_or_else(|| "embed stage len overflow".to_string())?;
            if byte_off + byte_len > stage.as_slice().len() || byte_len > self.d_z_cpu.bytes() {
                return Err(format!(
                    "embed stage overflow slot_base={host_slot_base} m={m} row_b={row_b}"
                ));
            }
            {
                let dst = &mut stage.as_mut_slice()[byte_off..byte_off + byte_len];
                for (i, &tok) in tokens.iter().enumerate() {
                    if tok < 0 || (tok as usize) >= vocab {
                        return Err(format!("token id {tok} out of vocab range 0..{vocab}"));
                    }
                    let src_off = (tok as usize) * row_b;
                    dst[i * row_b..(i + 1) * row_b]
                        .copy_from_slice(&table[src_off..src_off + row_b]);
                }
            }
            self.d_z_cpu.upload_async(
                &stage.as_slice()[byte_off..byte_off + byte_len],
                &self.stream,
            )?;
            Ok(byte_len)
        } else {
            // SAFETY: h_ids holds at least max_chunk >= m i32 elements.
            let ids_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_ids.as_mut_ptr() as *mut i32, m)
            };
            ids_s.copy_from_slice(tokens);
            self.d_ids.upload_async(ids_s, &self.stream)?;
            Ok(m * 4)
        }
    }

    fn prefetch_engram_host(
        &mut self,
        step: &BatchTokenStep<'_>,
        il: usize,
    ) -> Result<bool, String> {
        let (Some(ref eng), Some(mo)) = (&self.engram, self.engram_layer_map[il]) else {
            return Ok(false);
        };
        let ecfg = &self.weights.manifest.engram;
        let m = step.tokens.len();
        let raw_dst = &mut self.h_eng_raw.as_mut_slice()[..m * ENGRAM_COLS * ENGRAM_ROW_BYTES];
        let val_dst = &mut self.h_eng_valid.as_mut_slice()[..m * ENGRAM_COLS];
        if m == 1 {
            let pos = step.positions[0] as usize;
            engram_hash(
                ecfg,
                mo,
                step.tok_histories[0],
                pos,
                pos + 1,
                &mut self.scratch_row_ids,
                val_dst,
            );
            eng.reader.fetch_raw(&self.scratch_row_ids, raw_dst)?;
        } else {
            let mut pos_u32 = Vec::with_capacity(m);
            for &p in step.positions {
                pos_u32.push(p as u32);
            }
            let mut row_ids = vec![0u64; m * ENGRAM_COLS];
            engram_hash_batch(ecfg, mo, step.tok_histories, &pos_u32, &mut row_ids, val_dst);
            fetch_engram_raw_parallel(&eng.reader, &row_ids, raw_dst, 8)?;
        }
        Ok(true)
    }

    pub fn step_batch(&mut self, step: &BatchTokenStep<'_>) -> Result<Vec<f32>, String> {
        match self.step_batch_inner(step, None)? {
            StepBatchOut::Full(v) => Ok(v),
            StepBatchOut::Compact(_) => Err("unexpected compact logits in step_batch".to_string()),
        }
    }

    pub fn step_batch_compact(
        &mut self,
        step: &BatchTokenStep<'_>,
        row_margins: &[f32],
        row_min_counts: &[usize],
    ) -> Result<Vec<LogitRow>, String> {
        match self.step_batch_inner(step, Some((row_margins, row_min_counts, None)))? {
            StepBatchOut::Compact(v) => Ok(v),
            StepBatchOut::Full(_) => {
                Err("unexpected full logits in step_batch_compact".to_string())
            }
        }
    }

    pub fn step_batch_compact_with_z(
        &mut self,
        step: &BatchTokenStep<'_>,
        row_margins: &[f32],
        row_min_counts: &[usize],
        row_sampling: &[&SamplingParams],
    ) -> Result<Vec<LogitRow>, String> {
        match self.step_batch_inner(step, Some((row_margins, row_min_counts, Some(row_sampling))))? {
            StepBatchOut::Compact(v) => Ok(v),
            StepBatchOut::Full(_) => {
                Err("unexpected full logits in step_batch_compact_with_z".to_string())
            }
        }
    }

    fn step_batch_inner(
        &mut self,
        step: &BatchTokenStep<'_>,
        compact_req: Option<(&[f32], &[usize], Option<&[&SamplingParams]>)>,
    ) -> Result<StepBatchOut, String> {
        let m = step.tokens.len();
        if m == 0 {
            return Ok(if compact_req.is_some() {
                StepBatchOut::Compact(Vec::new())
            } else {
                StepBatchOut::Full(Vec::new())
            });
        }
        assert!(
            m <= self.max_chunk,
            "batch size {m} > max_chunk ({})",
            self.max_chunk
        );
        assert_eq!(
            step.positions.len(),
            m,
            "positions len {} != m ({m})",
            step.positions.len()
        );
        assert_eq!(
            step.tok_histories.len(),
            m,
            "tok_histories len {} != m ({m})",
            step.tok_histories.len()
        );
        assert_eq!(
            step.seq_states.len(),
            m,
            "seq_states len {} != m ({m})",
            step.seq_states.len()
        );
        assert_eq!(
            step.phys_slots.len(),
            m,
            "phys_slots len {} != m ({m})",
            step.phys_slots.len()
        );
        assert!(
            step.positions.iter().all(|&p| p >= 0),
            "negative token position in step_batch"
        );
        assert!(
            step.logit_rows.iter().all(|&r| r < m),
            "logit_rows index >= m ({m})"
        );
        assert!(
            step.logit_rows.len() <= MAX_LOGIT_ROWS,
            "logit_rows len {} > MAX_LOGIT_ROWS ({MAX_LOGIT_ROWS})",
            step.logit_rows.len()
        );

        let t_step = Instant::now();
        HY4_SCHED_CORE_PINNED.with(|done| {
            if !done.get() {
                let _ =
                    ti_cpu::pin_current_thread_to_free_physical_core(self.moe_pool.pinned_cpus());
                done.set(true);
            }
        });
        let mut step_telem = Hy4PhaseTelemetry::default();
        if self.vcache.n_slots > 0 {
            self.poll_vcache_completions()?;
            if self.vcache.in_spec_verify() {
                self.vcache.abort_spec_verify();
            }
        }
        let cfg = self.cfg().clone();
        let hi = true;
        let fp16_i = if self.prec.fp16_act { 1i32 } else { 0i32 };
        let kv_q8_i = if self.prec.kv_q8 || self.kv_pool.dtype.is_q8() {
            1i32
        } else {
            0i32
        };
        let mut prof = StepProfile::default();

        let contig_same_seq = if m >= 2 {
            let is_contig_pos = step.positions.windows(2).all(|w| w[1] == w[0] + 1);
            let is_same_seq = step.seq_states.windows(2).all(|w| {
                core::ptr::eq(w[0], w[1])
                    || (w[0].swa_ring_id == w[1].swa_ring_id
                        && w[0].block_table == w[1].block_table)
            });
            if is_contig_pos && is_same_seq {
                Some((step.positions[0], step.seq_states[0].swa_ring_id as i32))
            } else {
                None
            }
        } else {
            None
        };
        let distinct_seqs = if contig_same_seq.is_some() || m <= 1 {
            1usize
        } else {
            let mut seen_rings = [usize::MAX; 16];
            let mut n_dist = 0usize;
            for ss in step.seq_states {
                let r = ss.swa_ring_id;
                if !seen_rings[..n_dist].contains(&r) {
                    if n_dist < seen_rings.len() {
                        seen_rings[n_dist] = r;
                    }
                    n_dist += 1;
                }
            }
            n_dist.max(1)
        };
        if self.vcache.n_slots > 0 {
            self.vcache.set_step_regime(distinct_seqs, m > 8);
            self.vcache.reset_step_swap_budget();
        }
        let contig_prefill = if m >= 16 && self.cublas.is_some() {
            contig_same_seq
        } else {
            None
        };
        if contig_prefill.is_none() && m > self.bt_cap_rows {
            let vocab = self.weights.manifest.config.vocab;
            let n_emit = step.logit_rows.len();
            let mut full_out = if compact_req.is_none() {
                vec![0.0f32; n_emit * vocab]
            } else {
                Vec::new()
            };
            let mut compact_out: Vec<Option<LogitRow>> = if compact_req.is_some() {
                (0..n_emit).map(|_| None).collect()
            } else {
                Vec::new()
            };
            let mut cursor = 0usize;
            while cursor < m {
                let mut sub_end = cursor;
                while sub_end < m {
                    let mut r_end = sub_end + 1;
                    while r_end < m
                        && step.positions[r_end] == step.positions[r_end - 1] + 1
                        && (core::ptr::eq(step.seq_states[r_end], step.seq_states[sub_end])
                            || (step.seq_states[r_end].swa_ring_id
                                == step.seq_states[sub_end].swa_ring_id
                                && step.seq_states[r_end].block_table
                                    == step.seq_states[sub_end].block_table))
                    {
                        r_end += 1;
                    }
                    let r_len = r_end - sub_end;
                    if r_len >= 16 && self.cublas.is_some() {
                        if sub_end == cursor {
                            sub_end = r_end;
                        }
                        break;
                    }
                    if sub_end + r_len - cursor > self.bt_cap_rows {
                        if sub_end == cursor {
                            sub_end = (cursor + self.bt_cap_rows).min(r_end);
                        }
                        break;
                    }
                    sub_end = r_end;
                }
                let mut sub_logit_rows = Vec::new();
                let mut sub_emit_idx = Vec::new();
                for (ei, &r) in step.logit_rows.iter().enumerate() {
                    if r >= cursor && r < sub_end {
                        sub_logit_rows.push(r - cursor);
                        sub_emit_idx.push(ei);
                    }
                }
                let sub_step = BatchTokenStep {
                    tokens: &step.tokens[cursor..sub_end],
                    positions: &step.positions[cursor..sub_end],
                    tok_histories: &step.tok_histories[cursor..sub_end],
                    seq_states: &step.seq_states[cursor..sub_end],
                    phys_slots: &step.phys_slots[cursor..sub_end],
                    logit_rows: &sub_logit_rows,
                };
                let sub_out = if let Some((rm, rmc, rs_opt)) = compact_req {
                    let sub_rm: Vec<f32> = sub_emit_idx.iter().map(|&ei| rm[ei]).collect();
                    let sub_rmc: Vec<usize> = sub_emit_idx.iter().map(|&ei| rmc[ei]).collect();
                    let sub_rs: Vec<&SamplingParams> = rs_opt
                        .map(|rs| sub_emit_idx.iter().map(|&ei| rs[ei]).collect())
                        .unwrap_or_default();
                    let sub_req = Some((
                        sub_rm.as_slice(),
                        sub_rmc.as_slice(),
                        rs_opt.map(|_| sub_rs.as_slice()),
                    ));
                    self.step_batch_inner(&sub_step, sub_req)?
                } else {
                    self.step_batch_inner(&sub_step, None)?
                };
                match sub_out {
                    StepBatchOut::Full(v) => {
                        for (si, &ei) in sub_emit_idx.iter().enumerate() {
                            full_out[ei * vocab..(ei + 1) * vocab]
                                .copy_from_slice(&v[si * vocab..(si + 1) * vocab]);
                        }
                    }
                    StepBatchOut::Compact(rows) => {
                        for (si, row) in rows.into_iter().enumerate() {
                            compact_out[sub_emit_idx[si]] = Some(row);
                        }
                    }
                }
                cursor = sub_end;
            }
            return Ok(if compact_req.is_some() {
                StepBatchOut::Compact(
                    compact_out
                        .into_iter()
                        .map(|o| o.expect("missing split compact logit row"))
                        .collect(),
                )
            } else {
                StepBatchOut::Full(full_out)
            });
        }
        let has_swa_wrap_conflict = m > 1
            && self.cublas.is_some()
            && contig_same_seq.is_some_and(|(p0, _)| p0 + m as i32 > cfg.window as i32);
        let swa_stage_contig = if has_swa_wrap_conflict {
            contig_same_seq
        } else {
            contig_prefill
        };
        if contig_prefill.is_none() {
            assert!(
                m <= ATTN_SUBCHUNK,
                "non-contiguous batch size {m} > ATTN_SUBCHUNK ({ATTN_SUBCHUNK})"
            );
        }

        let is_single_spec = self.swa_snap_active
            && contig_same_seq.is_some()
            && step.logit_rows.len() == m
            && (2..16).contains(&m);
        let is_batched_spec = self.swa_snap_active
            && contig_same_seq.is_none()
            && step.logit_rows.len() == m
            && (3..16).contains(&m);
        let mut spec_row_is_anchor = [true; MAX_LOGIT_ROWS];
        if is_single_spec {
            for r in 1..m.min(MAX_LOGIT_ROWS) {
                spec_row_is_anchor[r] = false;
            }
        } else if is_batched_spec {
            for r in 1..m.min(MAX_LOGIT_ROWS) {
                if step.seq_states[r].swa_ring_id == step.seq_states[r - 1].swa_ring_id
                    && step.positions[r] == step.positions[r - 1] + 1
                {
                    spec_row_is_anchor[r] = false;
                }
            }
        }
        let spec_vcache_active = (is_single_spec || is_batched_spec) && self.vcache.n_slots > 0;
        if spec_vcache_active {
            self.vcache.begin_spec_verify();
        }

        let (pf_toks, dec_toks) =
            classify_step_tokens(m, contig_prefill.is_some(), step.logit_rows.len());
        step_telem.prefill_tokens = pf_toks;
        step_telem.decode_tokens = dec_toks;
        step_telem.steps = 1;

        let sb = self.swa_slot_bytes as u64;
        let win_u64 = cfg.window as u64;
        let mut dsa_kv_read_bytes = 0u64;
        let mut swa_kv_read_bytes = 0u64;
        for &p in step.positions {
            let sl = (p as u64).saturating_add(1);
            dsa_kv_read_bytes = dsa_kv_read_bytes.saturating_add(sl.saturating_mul(sb));
            swa_kv_read_bytes = swa_kv_read_bytes.saturating_add(sl.min(win_u64).saturating_mul(sb));
        }
        let kv_write_bytes = (m as u64).saturating_mul(sb);

        let max_blocks = self.kv_pool.max_dsa_blocks.max(1);
        let bt_rows = if contig_prefill.is_some() { 1 } else { m };
        {
            let t_h2d_in = Instant::now();
            let embed_bytes = self.stage_embed_tokens(step.tokens, 0)?;
            // SAFETY: pinned staging buffer h_pos holds at least m i32 elements.
            let pos_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_pos.as_mut_ptr() as *mut i32, m)
            };
            // SAFETY: pinned staging buffer h_phys_dsa holds at least m i32 elements.
            let pd_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_phys_dsa.as_mut_ptr() as *mut i32, m)
            };
            // SAFETY: pinned staging buffer h_phys_swa holds at least m i32 elements.
            let ps_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_phys_swa.as_mut_ptr() as *mut i32, m)
            };
            // SAFETY: pinned staging buffer h_swa_rings holds at least m i32 elements.
            let sr_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_swa_rings.as_mut_ptr() as *mut i32, m)
            };
            // SAFETY: pinned staging buffer h_seq_lens holds at least m i32 elements.
            let sl_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_seq_lens.as_mut_ptr() as *mut i32, m)
            };
            for i in 0..m {
                pos_s[i] = step.positions[i];
                pd_s[i] = step.phys_slots[i].0 as i32;
                ps_s[i] = step.phys_slots[i].1 as i32;
                sr_s[i] = step.seq_states[i].swa_ring_id as i32;
                sl_s[i] = step.positions[i] + 1;
            }
            self.d_pos.upload_async(pos_s, &self.stream)?;
            self.d_phys_dsa.upload_async(pd_s, &self.stream)?;
            self.d_phys_swa.upload_async(ps_s, &self.stream)?;
            self.d_swa_rings.upload_async(sr_s, &self.stream)?;
            self.d_seq_lens.upload_async(sl_s, &self.stream)?;
            let mut bt_ptrs: [&[u32]; MAX_LOGIT_ROWS] = [&[]; MAX_LOGIT_ROWS];
            let bt_pcie_bytes = if bt_rows <= MAX_LOGIT_ROWS {
                for i in 0..bt_rows {
                    bt_ptrs[i] = step.seq_states[i].block_table.as_slice();
                }
                self.upload_block_tables_dirty(&bt_ptrs[..bt_rows], max_blocks)?
            } else {
                let bt_vec: Vec<&[u32]> = (0..bt_rows)
                    .map(|i| step.seq_states[i].block_table.as_slice())
                    .collect();
                self.upload_block_tables_dirty(&bt_vec, max_blocks)?
            };
            step_telem.pcie_dma_us = step_telem
                .pcie_dma_us
                .saturating_add(t_h2d_in.elapsed().as_micros() as u64);
            step_telem.pcie_bytes_moved = step_telem
                .pcie_bytes_moved
                .saturating_add((m * 5 * 4 + bt_pcie_bytes + embed_bytes) as u64);
        }

        let t_emb = Instant::now();
        let any_sparse_decode = self.gpu_indexer_enabled
            && contig_prefill.is_none()
            && step.positions.iter().any(|&p| p >= cfg.index_topk as i32);
        let graph_key = if any_sparse_decode { m + 1000 } else { m };
        let is_graph_size =
            self.use_cuda_graphs && (1..=8).contains(&m) && !has_swa_wrap_conflict;
        let embed_chains_l0 = !self.has_engram_layer(0);
        let embed_chains_l1 = embed_chains_l0 && cfg.n_layers > 1 && !self.has_engram_layer(1);
        let mut capture_set: Option<DecodeGraphSet> =
            if is_graph_size && !self.decode_graphs.contains_key(&graph_key) {
                Some(DecodeGraphSet {
                    embed: {
                        self.stream.begin_capture()?;
                        self.launch_embed(m)?;
                        if embed_chains_l0 {
                            self.launch_layer_part_a(
                                0,
                                m,
                                max_blocks,
                                hi,
                                fp16_i,
                                kv_q8_i,
                                None,
                                any_sparse_decode,
                            )?;
                        }
                        if embed_chains_l1 {
                            self.launch_layer_part_a(
                                1,
                                m,
                                max_blocks,
                                hi,
                                fp16_i,
                                kv_q8_i,
                                None,
                                any_sparse_decode,
                            )?;
                        }
                        let g = self.stream.end_capture_instantiate()?;
                        g.launch(&self.stream)?;
                        g
                    },
                    engram: Vec::with_capacity(cfg.n_layers),
                    part_a: Vec::with_capacity(cfg.n_layers),
                    part_b: Vec::with_capacity(cfg.n_layers),
                    part_c: Vec::with_capacity(cfg.n_layers),
                    head: None,
                })
            } else {
                None
            };

        if let Some(ref gs) = self.decode_graphs.get(&graph_key).filter(|_| is_graph_size) {
            gs.embed.launch(&self.stream)?;
        } else if capture_set.is_none() {
            self.launch_embed(m)?;
        }
        step_telem.gpu_trunk_us = step_telem
            .gpu_trunk_us
            .saturating_add(t_emb.elapsed().as_micros() as u64);
        step_telem.vram_bytes_moved = step_telem
            .vram_bytes_moved
            .saturating_add((m * cfg.hidden) as u64);

        let has_graph_ready = is_graph_size && self.decode_graphs.contains_key(&graph_key);
        let use_part_c_graph = has_graph_ready || capture_set.is_some();
        let mut part_a_merged_until = if !use_part_c_graph {
            0usize
        } else if embed_chains_l1 {
            2usize
        } else if embed_chains_l0 {
            1usize
        } else {
            0usize
        };
        let mut unmerged_a_idx = 0usize;
        let allow_expert_fp16 = !self.moe_hi || m > ATTN_SUBCHUNK;
        let mut step_d2d_swaps = 0usize;
        let mut prefetched_engram_layer: Option<usize> = None;
        let mut engram_upload_pending_sync = false;

        for il in 0..cfg.n_layers {
            if self.engram.is_some() && self.engram_layer_map[il].is_some() {
                let t_eng = Instant::now();
                if prefetched_engram_layer == Some(il) {
                    prefetched_engram_layer = None;
                } else {
                    self.prefetch_engram_host(step, il)?;
                }
                let mut sub0 = 0usize;
                while sub0 < m {
                    let sub_m = (m - sub0).min(ATTN_SUBCHUNK);
                    {
                        let r_base = sub0 * ENGRAM_COLS * ENGRAM_ROW_BYTES;
                        let r_end = (sub0 + sub_m) * ENGRAM_COLS * ENGRAM_ROW_BYTES;
                        let v_base = sub0 * ENGRAM_COLS;
                        let v_end = (sub0 + sub_m) * ENGRAM_COLS;
                        let raw_dst = &self.h_eng_raw.as_slice()[r_base..r_end];
                        let val_dst = &self.h_eng_valid.as_slice()[v_base..v_end];
                        self.d_eng_raw.upload_async(raw_dst, &self.stream)?;
                        self.d_eng_valid.upload_async(val_dst, &self.stream)?;
                        engram_upload_pending_sync = true;
                    }

                    if has_graph_ready {
                        let g = self.decode_graphs[&graph_key].engram[il]
                            .as_ref()
                            .ok_or_else(|| format!("missing engram graph m={m} layer={il}"))?;
                        g.launch(&self.stream)?;
                    } else if let Some(ref mut cs) = capture_set {
                        self.stream.begin_capture()?;
                        self.launch_engram_gpu(il, m, hi)?;
                        let g = self.stream.end_capture_instantiate()?;
                        g.launch(&self.stream)?;
                        cs.engram.push(Some(g));
                    } else {
                        self.launch_engram_gpu_slice(il, sub0, sub_m, hi)?;
                    }
                    sub0 += sub_m;
                }
                let eng_us = t_eng.elapsed().as_micros() as u64;
                prof.engram_us += eng_us;
                step_telem.engram_us = step_telem.engram_us.saturating_add(eng_us);
                step_telem.pcie_bytes_moved = step_telem
                    .pcie_bytes_moved
                    .saturating_add((m * ENGRAM_COLS * (ENGRAM_ROW_BYTES + 1)) as u64);
                step_telem.vram_bytes_moved = step_telem
                    .vram_bytes_moved
                    .saturating_add(self.engram_layer_bytes[il]);
            } else if let Some(ref mut cs) = capture_set {
                cs.engram.push(None);
            }

            let use_hoisted_prefill = !has_graph_ready
                && capture_set.is_none()
                && contig_prefill.is_some()
                && self.can_hoist_prefill_layer(il, m);

            let t_ar = Instant::now();
            if has_graph_ready {
                if il >= part_a_merged_until {
                    self.decode_graphs[&graph_key].part_a[unmerged_a_idx].launch(&self.stream)?;
                    unmerged_a_idx += 1;
                }
            } else if let Some(ref mut cs) = capture_set {
                if il >= part_a_merged_until {
                    self.stream.begin_capture()?;
                    self.launch_layer_part_a(
                        il,
                        m,
                        max_blocks,
                        hi,
                        fp16_i,
                        kv_q8_i,
                        None,
                        any_sparse_decode,
                    )?;
                    let g = self.stream.end_capture_instantiate()?;
                    g.launch(&self.stream)?;
                    cs.part_a.push(g);
                }
            } else if let Some((p0_all, swa_ring)) =
                contig_prefill.filter(|_| use_hoisted_prefill)
            {
                self.launch_layer_part_a_hoisted(
                    il,
                    m,
                    max_blocks,
                    hi,
                    fp16_i,
                    kv_q8_i,
                    p0_all,
                    swa_ring,
                )?;
            } else {
                let mut sub0 = 0usize;
                while sub0 < m {
                    let sub_m = (m - sub0).min(ATTN_SUBCHUNK);
                    let sub_cp = swa_stage_contig.map(|(p0, ring)| (p0 + sub0 as i32, ring));
                    self.launch_layer_part_a_slice(
                        il,
                        sub0,
                        sub_m,
                        m,
                        max_blocks,
                        hi,
                        fp16_i,
                        kv_q8_i,
                        sub_cp,
                        any_sparse_decode,
                    )?;
                    sub0 += sub_m;
                }
            }

            let layer_kv_bytes = if self.layers[il].is_swa {
                swa_kv_read_bytes.saturating_add(kv_write_bytes)
            } else {
                dsa_kv_read_bytes.saturating_add(kv_write_bytes)
            };
            step_telem.vram_bytes_moved = step_telem
                .vram_bytes_moved
                .saturating_add(self.trunk_layer_bytes[il])
                .saturating_add(layer_kv_bytes);

            if il == 0 {
                if let Some(ref mut cs) = capture_set {
                    cs.part_b.push(None);
                    cs.part_c.push(None);
                }
                let ar_us = t_ar.elapsed().as_micros() as u64;
                prof.attn_router_us += ar_us;
                step_telem.kv_attn_us = step_telem.kv_attn_us.saturating_add(ar_us);
                if !engram_upload_pending_sync
                    && cfg.n_layers > 1
                    && self.engram.is_some()
                    && self.engram_layer_map[1].is_some()
                {
                    let t_pf = Instant::now();
                    if self.prefetch_engram_host(step, 1)? {
                        prefetched_engram_layer = Some(1);
                    }
                    let pf_us = t_pf.elapsed().as_micros() as u64;
                    prof.engram_us += pf_us;
                    step_telem.engram_us = step_telem.engram_us.saturating_add(pf_us);
                }
                continue;
            }

            let use_f16_zin_d2h = m > ATTN_SUBCHUNK && m * HY4_D * 2 <= self.d_q_b.bytes();
            if use_f16_zin_d2h {
                self.f32_to_f16_range(
                    self.d_z_in.as_device_ptr(),
                    self.d_q_b.as_device_ptr(),
                    m * HY4_D,
                )?;
            }
            self.ev_router_ready.record(&self.stream)?;
            self.stream_d2h.wait_event(&self.ev_router_ready)?;
            let n_pairs = m * HY4_TOPK;
            // SAFETY: pinned h_eids, h_ew, and h_z_in buffers are sized for max_chunk * HY4_TOPK and max_chunk * HY4_D f32s.
            unsafe {
                let eids_host =
                    core::slice::from_raw_parts_mut(self.h_eids.as_mut_ptr() as *mut i32, n_pairs);
                let ew_host =
                    core::slice::from_raw_parts_mut(self.h_ew.as_mut_ptr() as *mut f32, n_pairs);
                self.d_eids.download_async(eids_host, &self.stream_d2h)?;
                self.d_ew.download_async(ew_host, &self.stream_d2h)?;
                if use_f16_zin_d2h {
                    let zin_f16_host = core::slice::from_raw_parts_mut(
                        self.h_z_in.as_mut_ptr() as *mut u16,
                        m * HY4_D,
                    );
                    self.d_q_b.download_async(zin_f16_host, &self.stream_d2h)?;
                } else {
                    let zin_host = core::slice::from_raw_parts_mut(
                        self.h_z_in.as_mut_ptr() as *mut f32,
                        m * HY4_D,
                    );
                    self.d_z_in.download_async(zin_host, &self.stream_d2h)?;
                }
            }
            self.ev_d2h_done.record(&self.stream_d2h)?;
            let zin_d2h_bytes = if use_f16_zin_d2h {
                m * HY4_D * 2
            } else {
                m * HY4_D * 4
            };
            step_telem.pcie_bytes_moved = step_telem
                .pcie_bytes_moved
                .saturating_add((n_pairs * 8 + zin_d2h_bytes) as u64);

            if has_graph_ready {
                self.decode_graphs[&graph_key].part_b[il]
                    .as_ref()
                    .ok_or_else(|| format!("missing part_b graph m={m} layer={il}"))?
                    .launch(&self.stream)?;
            } else if let Some(ref mut cs) = capture_set {
                self.stream.begin_capture()?;
                self.launch_layer_part_b_shared(il, m, hi)?;
                let g = self.stream.end_capture_instantiate()?;
                g.launch(&self.stream)?;
                cs.part_b.push(Some(g));
            } else if use_hoisted_prefill {
                self.launch_layer_part_b_shared_hoisted(il, m)?;
            } else {
                let mut sub0 = 0usize;
                while sub0 < m {
                    let sub_m = (m - sub0).min(ATTN_SUBCHUNK);
                    self.launch_layer_part_b_shared_slice(il, sub0, sub_m, hi)?;
                    sub0 += sub_m;
                }
            }

            if !engram_upload_pending_sync
                && il + 1 < cfg.n_layers
                && self.engram.is_some()
                && self.engram_layer_map[il + 1].is_some()
            {
                let t_pf = Instant::now();
                if self.prefetch_engram_host(step, il + 1)? {
                    prefetched_engram_layer = Some(il + 1);
                }
                let pf_us = t_pf.elapsed().as_micros() as u64;
                prof.engram_us += pf_us;
                step_telem.engram_us = step_telem.engram_us.saturating_add(pf_us);
            }

            self.ev_d2h_done.synchronize()?;
            engram_upload_pending_sync = false;
            let ar_us = t_ar.elapsed().as_micros() as u64;
            prof.attn_router_us += ar_us;
            step_telem.kv_attn_us = step_telem.kv_attn_us.saturating_add(ar_us);
            let t_gpu_moe = Instant::now();

            let is_prefill = m >= 16;
            let ml = il - 1;
            let base_ml = ml * HY4_E;
            let mut has_cpu = false;
            let mut total_gpu_pairs = 0usize;
            let mut active_mask = [0u64; 8];
            let mut pf_vcache_cnt = [0u16; HY4_E];
            {
                // SAFETY: ev_d2h_done synchronized; h_eids holds n_pairs valid i32s.
                let eids_host = unsafe {
                    core::slice::from_raw_parts(self.h_eids.as_ptr() as *const i32, n_pairs)
                };
                // SAFETY: ev_d2h_done synchronized; h_ew holds n_pairs valid f32s.
                let ew_host = unsafe {
                    core::slice::from_raw_parts(self.h_ew.as_ptr() as *const f32, n_pairs)
                };
                self.scratch_cpu_eids[..n_pairs].copy_from_slice(eids_host);
                self.scratch_gpu_eids.clear();
                self.scratch_pcie_eids.clear();
                self.scratch_layer_misses.clear();

                let use_pcie_decode = !is_prefill && self.pcie_miss_frac > 0.0;
                let use_pcie_prefill = m >= ATTN_SUBCHUNK && self.prefill_cpu_frac < 1.0;
                let record_prof = self.record_profile_path.is_some();
                for q in 0..n_pairs {
                    let e = eids_host[q] as usize;
                    let ew = ew_host[q];
                    if e < HY4_E {
                        active_mask[e >> 6] |= 1u64 << (e & 63);
                    }
                    if record_prof && e < HY4_E {
                        self.expert_counts[base_ml + e] += 1;
                    }
                    let tok_row = q / HY4_TOPK;
                    let row_is_anchor = !spec_vcache_active
                        || (tok_row < MAX_LOGIT_ROWS && spec_row_is_anchor[tok_row]);
                    if self.vcache.n_slots > 0 && e < HY4_E {
                        if is_prefill {
                            pf_vcache_cnt[e] = pf_vcache_cnt[e].saturating_add(1);
                        } else {
                            let res_slot = self.vram_experts[base_ml + e]
                                .and_then(|ge| (ge.vcache_slot >= 0).then_some(ge.vcache_slot as usize));
                            if spec_vcache_active && !row_is_anchor {
                                self.vcache.record_spec_row_access(tok_row, ml, e, ew, res_slot);
                            } else {
                                self.vcache.touch_decode_hit(ml, e, ew, res_slot);
                            }
                        }
                    }
                    if self.vram_experts_loaded > 0
                        && e < HY4_E
                        && self.vram_experts[base_ml + e].is_some()
                    {
                        self.scratch_cpu_eids[q] = -1;
                        prof.vram_hits += 1;
                        step_telem.vcache_hits = step_telem.vcache_hits.saturating_add(1);
                        if self.scratch_gpu_counts[e] == 0 {
                            self.scratch_gpu_eids.push(e);
                        }
                        self.scratch_gpu_counts[e] += 1;
                        total_gpu_pairs += 1;
                    } else {
                        has_cpu = true;
                        prof.cpu_misses += 1;
                        step_telem.vcache_misses = step_telem.vcache_misses.saturating_add(1);
                        if !is_prefill && self.vcache.n_slots > 0 && e < HY4_E && row_is_anchor {
                            self.scratch_layer_misses.push((e, ew));
                        }
                        if (use_pcie_decode || use_pcie_prefill)
                            && e < HY4_E
                            && self.weights.arena.expert(ml, e).is_some()
                        {
                            if self.scratch_miss_counts[e] == 0 {
                                self.scratch_pcie_eids.push(e);
                            }
                            self.scratch_miss_counts[e] += 1;
                        }
                    }
                }
                if !self.scratch_pcie_eids.is_empty() {
                    self.scratch_pcie_scores.clear();
                    if is_prefill {
                        let mut total_miss_bytes = 0usize;
                        let mut total_miss_pairs = 0usize;
                        let min_pcie_cnt = PREFILL_PCIE_MIN_CNT;
                        for &e in &self.scratch_pcie_eids {
                            let body_bytes = self
                                .weights
                                .arena
                                .expert(ml, e)
                                .map_or(0, |(mt, _)| mt.body_bytes);
                            let cnt = self.scratch_miss_counts[e];
                            total_miss_bytes = total_miss_bytes.saturating_add(body_bytes);
                            total_miss_pairs = total_miss_pairs.saturating_add(cnt);
                            if cnt >= min_pcie_cnt && body_bytes > 0 {
                                self.scratch_pcie_scores
                                    .push((e, (cnt as f32) / (body_bytes as f32)));
                            } else {
                                self.scratch_miss_counts[e] = 0;
                            }
                        }
                        self.scratch_pcie_scores
                            .sort_by(|a, b| b.1.total_cmp(&a.1));
                        self.scratch_pcie_eids.clear();
                        if m >= ATTN_SUBCHUNK {
                            self.scratch_pcie_cands.clear();
                            for &(e, _) in &self.scratch_pcie_scores {
                                let body_bytes = self
                                    .weights
                                    .arena
                                    .expert(ml, e)
                                    .map_or(0, |(mt, _)| mt.body_bytes);
                                self.scratch_pcie_cands
                                    .push((body_bytes, self.scratch_miss_counts[e]));
                            }
                            let n_take = choose_hy4_prefill_pcie_take(
                                self.prefill_cpu_frac,
                                self.scratch_gpu_eids.len(),
                                total_gpu_pairs,
                                total_miss_bytes,
                                total_miss_pairs,
                                &self.scratch_pcie_cands,
                            );
                            for &(e, _) in self.scratch_pcie_scores.iter().take(n_take) {
                                self.scratch_pcie_eids.push(e);
                            }
                            for &(e, _) in self.scratch_pcie_scores.iter().skip(n_take) {
                                self.scratch_miss_counts[e] = 0;
                            }
                        } else {
                            let pcie_byte_budget = ((total_miss_bytes as f64)
                                * (1.0 - self.prefill_cpu_frac as f64))
                                .round() as usize;
                            let mut pcie_bytes = 0usize;
                            for &(e, _) in &self.scratch_pcie_scores {
                                let body_bytes = self
                                    .weights
                                    .arena
                                    .expert(ml, e)
                                    .map_or(0, |(mt, _)| mt.body_bytes);
                                if body_bytes > 0
                                    && (pcie_bytes + body_bytes <= pcie_byte_budget
                                        || (pcie_bytes == 0 && pcie_byte_budget > 0))
                                {
                                    self.scratch_pcie_eids.push(e);
                                    pcie_bytes = pcie_bytes.saturating_add(body_bytes);
                                } else {
                                    self.scratch_miss_counts[e] = 0;
                                }
                            }
                        }
                    } else {
                        for &e in &self.scratch_pcie_eids {
                            let body_bytes = self
                                .weights
                                .arena
                                .expert(ml, e)
                                .map_or(0, |(mt, _)| mt.body_bytes);
                            if body_bytes > 0 {
                                let s = ((self.scratch_miss_counts[e] as f32) * 100.0
                                    + self.vcache.score(ml, e))
                                    / (body_bytes as f32);
                                self.scratch_pcie_scores.push((e, s));
                            } else {
                                self.scratch_miss_counts[e] = 0;
                            }
                        }
                        let n_cand = self.scratch_pcie_scores.len();
                        let raw = ((self.scratch_pcie_eids.len() as f32) * self.pcie_miss_frac)
                            .round() as usize;
                        let n_pcie = if n_cand == 0 {
                            0
                        } else {
                            let min_take = if self.pcie_miss_frac >= 0.12 { 1 } else { 0 };
                            raw.clamp(min_take, n_cand)
                        };
                        self.scratch_pcie_scores
                            .sort_by(|a, b| b.1.total_cmp(&a.1));
                        self.scratch_pcie_eids.clear();
                        for &(e, _) in self.scratch_pcie_scores.iter().take(n_pcie) {
                            self.scratch_pcie_eids.push(e);
                        }
                        for &(e, _) in self.scratch_pcie_scores.iter().skip(n_pcie) {
                            self.scratch_miss_counts[e] = 0;
                        }
                    }
                    if !self.scratch_pcie_eids.is_empty() {
                        has_cpu = false;
                        for q in 0..n_pairs {
                            let e_i = self.scratch_cpu_eids[q];
                            if e_i >= 0 {
                                let eu = e_i as usize;
                                if eu < HY4_E && self.scratch_miss_counts[eu] > 0 {
                                    self.scratch_cpu_eids[q] = -1;
                                    total_gpu_pairs += 1;
                                } else {
                                    has_cpu = true;
                                }
                            }
                        }
                    }
                }
            }

            let t_cpu_start = Instant::now();
            let cpu_hi = !allow_expert_fp16;
            let use_f16_zcpu_h2d = m > ATTN_SUBCHUNK;
            let cpu_gen = if has_cpu {
                // SAFETY: ev_d2h_done synchronized; h_ew holds n_pairs valid f32s.
                let ew_host = unsafe {
                    core::slice::from_raw_parts(self.h_ew.as_ptr() as *const f32, n_pairs)
                };
                if use_f16_zcpu_h2d {
                    // SAFETY: h_z_cpu is exclusively owned by CPU MoE pool until wait_layer completes and holds m * HY4_D f32s >= m * HY4_D u16s.
                    let zcpu_f16_host = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_z_cpu.as_mut_ptr() as *mut u16,
                            m * HY4_D,
                        )
                    };
                    if use_f16_zin_d2h {
                        // SAFETY: ev_d2h_done synchronized; h_z_in holds m * HY4_D valid u16 fp16 values.
                        let zin_f16_host = unsafe {
                            core::slice::from_raw_parts(
                                self.h_z_in.as_ptr() as *const u16,
                                m * HY4_D,
                            )
                        };
                        Some(self.moe_pool.submit_layer_f16_out_f16_async(
                            &self.weights.arena,
                            ml,
                            m,
                            zin_f16_host,
                            &self.scratch_cpu_eids[..n_pairs],
                            ew_host,
                            zcpu_f16_host,
                            cpu_hi,
                            2,
                        ))
                    } else {
                        // SAFETY: ev_d2h_done synchronized; h_z_in holds m * HY4_D valid f32s.
                        let zin_host = unsafe {
                            core::slice::from_raw_parts(
                                self.h_z_in.as_ptr() as *const f32,
                                m * HY4_D,
                            )
                        };
                        Some(self.moe_pool.submit_layer_f32_out_f16_async(
                            &self.weights.arena,
                            ml,
                            m,
                            zin_host,
                            &self.scratch_cpu_eids[..n_pairs],
                            ew_host,
                            zcpu_f16_host,
                            cpu_hi,
                            2,
                        ))
                    }
                } else {
                    // SAFETY: h_z_cpu is exclusively owned by CPU MoE pool until wait_layer completes.
                    let zcpu_host = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_z_cpu.as_mut_ptr() as *mut f32,
                            m * HY4_D,
                        )
                    };
                    if use_f16_zin_d2h {
                        // SAFETY: ev_d2h_done synchronized; h_z_in holds m * HY4_D valid u16 fp16 values.
                        let zin_f16_host = unsafe {
                            core::slice::from_raw_parts(
                                self.h_z_in.as_ptr() as *const u16,
                                m * HY4_D,
                            )
                        };
                        Some(self.moe_pool.submit_layer_f16_async(
                            &self.weights.arena,
                            ml,
                            m,
                            zin_f16_host,
                            &self.scratch_cpu_eids[..n_pairs],
                            ew_host,
                            zcpu_host,
                            cpu_hi,
                            2,
                        ))
                    } else {
                        // SAFETY: ev_d2h_done synchronized; h_z_in holds m * HY4_D valid f32s.
                        let zin_host = unsafe {
                            core::slice::from_raw_parts(
                                self.h_z_in.as_ptr() as *const f32,
                                m * HY4_D,
                            )
                        };
                        Some(self.moe_pool.submit_layer_f32_async(
                            &self.weights.arena,
                            ml,
                            m,
                            zin_host,
                            &self.scratch_cpu_eids[..n_pairs],
                            ew_host,
                            zcpu_host,
                            cpu_hi,
                            2,
                        ))
                    }
                }
            } else {
                None
            };

            let pcie_prequeued = if is_prefill && !self.scratch_pcie_eids.is_empty() {
                let t_pcie_pre = Instant::now();
                let first_eid = self.scratch_pcie_eids[0];
                let skip0 =
                    self.can_skip_pcie_repack(self.scratch_miss_counts[first_eid], allow_expert_fp16);
                let b0 = self.enqueue_pcie_upload(0, ml, first_eid, skip0)?;
                step_telem.pcie_bytes_moved = step_telem.pcie_bytes_moved.saturating_add(b0);
                if self.scratch_pcie_eids.len() > 1 {
                    let second_eid = self.scratch_pcie_eids[1];
                    let skip1 = self.can_skip_pcie_repack(
                        self.scratch_miss_counts[second_eid],
                        allow_expert_fp16,
                    );
                    let b1 = self.enqueue_pcie_upload(1, ml, second_eid, skip1)?;
                    step_telem.pcie_bytes_moved = step_telem.pcie_bytes_moved.saturating_add(b1);
                }
                step_telem.pcie_dma_us = step_telem
                    .pcie_dma_us
                    .saturating_add(t_pcie_pre.elapsed().as_micros() as u64);
                true
            } else {
                false
            };

            if is_prefill && self.vcache.n_slots > 0 {
                let large_prefill = m >= ATTN_SUBCHUNK;
                for (e, &cnt) in pf_vcache_cnt.iter().enumerate() {
                    if cnt > 0 {
                        let res_slot = self.vram_experts[base_ml + e]
                            .and_then(|ge| (ge.vcache_slot >= 0).then_some(ge.vcache_slot as usize));
                        if large_prefill {
                            self.vcache.record_prefill_chunk_access(ml, e, cnt, res_slot);
                        } else {
                            let reps = if cnt >= 64 {
                                4usize
                            } else if cnt >= 16 {
                                3usize
                            } else if cnt >= 4 {
                                2usize
                            } else {
                                1usize
                            };
                            self.vcache.touch_decode_hit(ml, e, 0.0625, res_slot);
                            for _ in 1..reps {
                                self.vcache.record_access(ml, e, 0.0625);
                            }
                        }
                    }
                }
            }

            {
                // SAFETY: ev_d2h_done synchronized; h_eids holds n_pairs valid i32s.
                let eids_host = unsafe {
                    core::slice::from_raw_parts(self.h_eids.as_ptr() as *const i32, n_pairs)
                };
                // SAFETY: ev_d2h_done synchronized; h_ew holds n_pairs valid f32s.
                let ew_host = unsafe {
                    core::slice::from_raw_parts(self.h_ew.as_ptr() as *const f32, n_pairs)
                };
                if !is_prefill {
                    self.scratch_pos_of[..n_pairs].fill(-1);
                }
                self.scratch_gpu_q_flat.clear();
                self.scratch_gpu_tok_idx.clear();
                self.scratch_gpu_tok_w.clear();
                self.scratch_m1_eids.clear();
                self.scratch_m2_eids.clear();
                if total_gpu_pairs > 0 {
                    self.scratch_gpu_eids.sort_unstable();
                    let mut off = 0usize;
                    if !is_prefill {
                        for &e in &self.scratch_gpu_eids {
                            if self.scratch_gpu_counts[e] == 1 {
                                self.scratch_gpu_offsets[e] = off;
                                self.scratch_gpu_cursors[e] = off;
                                off += 1;
                            }
                        }
                        for &e in &self.scratch_gpu_eids {
                            let cnt = self.scratch_gpu_counts[e];
                            if cnt > 1 {
                                self.scratch_gpu_offsets[e] = off;
                                self.scratch_gpu_cursors[e] = off;
                                off += cnt;
                            }
                        }
                    } else {
                        for &e in &self.scratch_gpu_eids {
                            self.scratch_gpu_offsets[e] = off;
                            self.scratch_gpu_cursors[e] = off;
                            off += self.scratch_gpu_counts[e];
                        }
                    }
                    for &e in &self.scratch_pcie_eids {
                        self.scratch_gpu_offsets[e] = off;
                        self.scratch_gpu_cursors[e] = off;
                        off += self.scratch_miss_counts[e];
                    }
                    if is_prefill {
                        self.scratch_gpu_tok_idx.resize(total_gpu_pairs, 0);
                        self.scratch_gpu_tok_w.resize(total_gpu_pairs, 0.0);
                        for q in 0..n_pairs {
                            if self.scratch_cpu_eids[q] < 0 {
                                let e = eids_host[q] as usize;
                                let dst = self.scratch_gpu_cursors[e];
                                self.scratch_gpu_tok_idx[dst] = (q / HY4_TOPK) as i32;
                                self.scratch_gpu_tok_w[dst] = ew_host[q];
                                self.scratch_gpu_cursors[e] = dst + 1;
                            }
                        }
                    } else {
                        self.scratch_gpu_q_flat.resize(total_gpu_pairs, 0);
                        for q in 0..n_pairs {
                            if self.scratch_cpu_eids[q] < 0 {
                                let e = eids_host[q] as usize;
                                let dst = self.scratch_gpu_cursors[e];
                                self.scratch_gpu_q_flat[dst] = q;
                                self.scratch_gpu_cursors[e] = dst + 1;
                            }
                        }
                        self.scratch_gpu_tok_idx.resize(total_gpu_pairs, 0);
                        for (p_cur, &q) in self.scratch_gpu_q_flat.iter().enumerate() {
                            self.scratch_pos_of[q] = p_cur as i32;
                            self.scratch_gpu_tok_idx[p_cur] = (q / HY4_TOPK) as i32;
                        }
                        for &eid in &self.scratch_gpu_eids {
                            let mg = self.scratch_gpu_counts[eid];
                            let p_off = self.scratch_gpu_offsets[eid];
                            if mg == 1 {
                                let tok = self.scratch_gpu_tok_idx[p_off] as usize;
                                self.scratch_m1_eids.push((eid, tok, p_off));
                            } else {
                                self.scratch_m2_eids.push((eid, mg, p_off));
                            }
                        }
                    }
                }
            }

            if has_cpu {
                self.scratch_cpu_unique_eids.clear();
                for &e_i in &self.scratch_cpu_eids[..n_pairs] {
                    if e_i >= 0 {
                        let eu = e_i as usize;
                        if eu < HY4_E && self.scratch_cpu_seen[eu] == 0 {
                            self.scratch_cpu_seen[eu] = 1;
                            self.scratch_cpu_unique_eids.push(eu);
                        }
                    }
                }
                for &eu in &self.scratch_cpu_unique_eids {
                    self.scratch_cpu_seen[eu] = 0;
                    if let Some((meta, _)) = self.weights.arena.expert(ml, eu) {
                        step_telem.ddr4_bytes_moved = step_telem
                            .ddr4_bytes_moved
                            .saturating_add(meta.body_bytes as u64);
                    }
                }
            }

            let n_gp = self.scratch_gpu_eids.len();
            let n_pcie = self.scratch_pcie_eids.len();
            let mut pos_of_on_d2h = false;
            let mut tasks_waited = false;
            if total_gpu_pairs > 0 {
                let use_fused_decode_gpu = !is_prefill
                    && m <= 8
                    && n_pcie == 0
                    && self.scratch_m1_eids.len() + self.scratch_m2_eids.len()
                        <= MAX_GPU_MOE_TASKS
                    && self.scratch_m2_eids.iter().all(|&(_, mg, _)| mg <= 8)
                    && 8 + total_gpu_pairs <= ATTN_SUBCHUNK
                    && (8 + total_gpu_pairs) * HY4_D * 2 <= self.d_q12.bytes();
                let need_tok_idx_h2d = is_prefill
                    || (!use_fused_decode_gpu && !self.scratch_m2_eids.is_empty())
                    || self
                        .scratch_pcie_eids
                        .iter()
                        .any(|&e| self.scratch_miss_counts[e] > 1);
                if need_tok_idx_h2d {
                    // SAFETY: h_gpu_tok_idx holds at least max_chunk * HY4_TOPK i32 elements.
                    let idx_host = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_gpu_tok_idx.as_mut_ptr() as *mut i32,
                            self.scratch_gpu_tok_idx.len(),
                        )
                    };
                    idx_host.copy_from_slice(&self.scratch_gpu_tok_idx);
                    self.d_gpu_tok_idx.upload_async(idx_host, &self.stream)?;
                    step_telem.pcie_bytes_moved = step_telem
                        .pcie_bytes_moved
                        .saturating_add((self.scratch_gpu_tok_idx.len() * 4) as u64);
                }
                if is_prefill {
                    // SAFETY: h_gpu_tok_w holds at least max_chunk * HY4_TOPK f32 elements.
                    let w_host = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_gpu_tok_w.as_mut_ptr() as *mut f32,
                            self.scratch_gpu_tok_w.len(),
                        )
                    };
                    w_host.copy_from_slice(&self.scratch_gpu_tok_w);
                    self.d_gpu_tok_w.upload_async(w_host, &self.stream)?;
                    step_telem.pcie_bytes_moved = step_telem
                        .pcie_bytes_moved
                        .saturating_add((self.scratch_gpu_tok_w.len() * 4) as u64);
                    let mut n_z = (m * HY4_D) as i32;
                    let mut pzo = self.d_z_out.as_device_ptr();
                    // SAFETY: d_z_out holds m * HY4_D f32 elements within allocated device buffer.
                    unsafe {
                        let mut a: [*mut c_void; 2] = [
                            &mut pzo as *mut _ as *mut c_void,
                            &mut n_z as *mut _ as *mut c_void,
                        ];
                        self.kernels.k_zero_f32.launch(
                            (((m * HY4_D + 255) / 256) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                } else {
                    // SAFETY: h_pos_of holds at least ATTN_SUBCHUNK * HY4_TOPK i32 elements.
                    let pos_of_s = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_pos_of.as_mut_ptr() as *mut i32,
                            n_pairs,
                        )
                    };
                    pos_of_s.copy_from_slice(&self.scratch_pos_of[..n_pairs]);
                    self.d_pos_of.upload_async(pos_of_s, &self.stream_d2h)?;
                    pos_of_on_d2h = true;
                    step_telem.pcie_bytes_moved = step_telem
                        .pcie_bytes_moved
                        .saturating_add((n_pairs * 4) as u64);
                }
            }

            let mut d2d_swaps = 0usize;
            if is_prefill {
                let vram_base_opt = self.d_vram_experts.as_ref().map(|b| b.as_device_ptr());
                let y_base = self.d_y_pairs.as_device_ptr();
                if n_pcie > 0 {
                    let t_pcie_loop = Instant::now();
                    if !pcie_prequeued {
                        let first_eid = self.scratch_pcie_eids[0];
                        let skip0 = self.can_skip_pcie_repack(
                            self.scratch_miss_counts[first_eid],
                            allow_expert_fp16,
                        );
                        let b0 = self.enqueue_pcie_upload(0, ml, first_eid, skip0)?;
                        step_telem.pcie_bytes_moved =
                            step_telem.pcie_bytes_moved.saturating_add(b0);
                        if n_pcie > 1 {
                            let second_eid = self.scratch_pcie_eids[1];
                            let skip1 = self.can_skip_pcie_repack(
                                self.scratch_miss_counts[second_eid],
                                allow_expert_fp16,
                            );
                            let b1 = self.enqueue_pcie_upload(1, ml, second_eid, skip1)?;
                            step_telem.pcie_bytes_moved =
                                step_telem.pcie_bytes_moved.saturating_add(b1);
                        }
                    }
                    let mut gi = 0usize;
                    if vram_base_opt.is_none() {
                        for &eid in &self.scratch_gpu_eids {
                            self.scratch_gpu_counts[eid] = 0;
                        }
                        gi = n_gp;
                    } else if n_gp > 0 {
                        let base = vram_base_opt.unwrap_or(0);
                        let target0 = (n_gp / (n_pcie + 1)).max(1).min(n_gp);
                        while gi < target0 {
                            let eid = self.scratch_gpu_eids[gi];
                            let mg = self.scratch_gpu_counts[eid];
                            let p_off = self.scratch_gpu_offsets[eid];
                            self.scratch_gpu_counts[eid] = 0;
                            let ge = self.vram_experts[base_ml + eid].ok_or_else(|| {
                                format!("missing vram expert entry ml={ml} eid={eid}")
                            })?;
                            if let Some((meta, _)) = self.weights.arena.expert(ml, eid) {
                                step_telem.vram_bytes_moved = step_telem
                                    .vram_bytes_moved
                                    .saturating_add(meta.body_bytes as u64);
                            }
                            self.launch_one_gpu_expert(
                                base,
                                ge.dev_offset,
                                ge.dn_off,
                                ge.gu_code,
                                ge.dn_code,
                                mg,
                                p_off,
                                y_base,
                                cfg.swiglu_limit,
                                allow_expert_fp16,
                            )?;
                            self.scatter_add_gpu_expert(mg, p_off)?;
                            gi += 1;
                        }
                    }

                    for pi in 0..n_pcie {
                        let buf = pi & 1;
                        let eid = self.scratch_pcie_eids[pi];
                        let mg = self.scratch_miss_counts[eid];
                        let p_off = self.scratch_gpu_offsets[eid];
                        self.scratch_miss_counts[eid] = 0;
                        self.stream.wait_event(&self.ev_pcie_ready[buf])?;
                        if let Some((body_bytes, dn_off, gu_code, dn_code)) = self
                            .weights
                            .arena
                            .expert(ml, eid)
                            .map(|(mt, _)| (mt.body_bytes, mt.dn_off, mt.gu_code, mt.dn_code))
                        {
                            let scratch_ptr = self.pcie_scratch_ptr(buf);
                            let is_r4 = self.can_skip_pcie_repack(mg, allow_expert_fp16);
                            step_telem.vram_bytes_moved = step_telem
                                .vram_bytes_moved
                                .saturating_add(body_bytes as u64);
                            self.launch_one_gpu_expert_with_layout(
                                scratch_ptr,
                                0,
                                dn_off,
                                gu_code,
                                dn_code,
                                mg,
                                p_off,
                                y_base,
                                cfg.swiglu_limit,
                                allow_expert_fp16,
                                is_r4,
                            )?;
                            self.scatter_add_gpu_expert(mg, p_off)?;
                            if m >= ATTN_SUBCHUNK
                                && self.vcache.n_slots > 0
                                && d2d_swaps < PREFILL_D2D_MAX_SWAPS_PER_LAYER
                            {
                                if let Some(ref vram_buf) = self.d_vram_experts {
                                    if let Some(cmd) =
                                        self.vcache.try_promote_prefill_eid_with_active(
                                            ml,
                                            eid,
                                            &mut self.vram_experts,
                                            body_bytes,
                                            dn_off,
                                            gu_code,
                                            dn_code,
                                            Some(&active_mask),
                                        )
                                    {
                                        if is_r4 {
                                            self.promote_r4_expert_to_vram_soa8(
                                                vram_buf,
                                                cmd.dev_offset,
                                                scratch_ptr,
                                                dn_off,
                                                gu_code,
                                                dn_code,
                                            )?;
                                        } else {
                                            vram_buf.copy_from_dev_async(
                                                cmd.dev_offset,
                                                scratch_ptr,
                                                body_bytes,
                                                &self.stream,
                                            )?;
                                        }
                                        step_telem.vram_bytes_moved = step_telem
                                            .vram_bytes_moved
                                            .saturating_add(body_bytes as u64);
                                        self.pending_d2d_promotes.push(cmd);
                                        d2d_swaps += 1;
                                    }
                                }
                            }
                        }
                        self.ev_pcie_done[buf].record(&self.stream)?;
                        if pi + 2 < n_pcie {
                            let next_eid = self.scratch_pcie_eids[pi + 2];
                            let skip_next = self.can_skip_pcie_repack(
                                self.scratch_miss_counts[next_eid],
                                allow_expert_fp16,
                            );
                            let next_bytes =
                                self.enqueue_pcie_upload(buf, ml, next_eid, skip_next)?;
                            step_telem.pcie_bytes_moved =
                                step_telem.pcie_bytes_moved.saturating_add(next_bytes);
                        }
                        if let Some(base) = vram_base_opt {
                            let target_gi = (((pi + 2) * n_gp) / (n_pcie + 1)).min(n_gp);
                            while gi < target_gi {
                                let geid = self.scratch_gpu_eids[gi];
                                let gmg = self.scratch_gpu_counts[geid];
                                let gp_off = self.scratch_gpu_offsets[geid];
                                self.scratch_gpu_counts[geid] = 0;
                                let ge = self.vram_experts[base_ml + geid].ok_or_else(|| {
                                    format!("missing vram expert entry ml={ml} eid={geid}")
                                })?;
                                if let Some((meta, _)) = self.weights.arena.expert(ml, geid) {
                                    step_telem.vram_bytes_moved = step_telem
                                        .vram_bytes_moved
                                        .saturating_add(meta.body_bytes as u64);
                                }
                                self.launch_one_gpu_expert(
                                    base,
                                    ge.dev_offset,
                                    ge.dn_off,
                                    ge.gu_code,
                                    ge.dn_code,
                                    gmg,
                                    gp_off,
                                    y_base,
                                    cfg.swiglu_limit,
                                    allow_expert_fp16,
                                )?;
                                self.scatter_add_gpu_expert(gmg, gp_off)?;
                                gi += 1;
                            }
                        }
                    }

                    if let Some(base) = vram_base_opt {
                        while gi < n_gp {
                            let geid = self.scratch_gpu_eids[gi];
                            let gmg = self.scratch_gpu_counts[geid];
                            let gp_off = self.scratch_gpu_offsets[geid];
                            self.scratch_gpu_counts[geid] = 0;
                            let ge = self.vram_experts[base_ml + geid].ok_or_else(|| {
                                format!("missing vram expert entry ml={ml} eid={geid}")
                            })?;
                            if let Some((meta, _)) = self.weights.arena.expert(ml, geid) {
                                step_telem.vram_bytes_moved = step_telem
                                    .vram_bytes_moved
                                    .saturating_add(meta.body_bytes as u64);
                            }
                            self.launch_one_gpu_expert(
                                base,
                                ge.dev_offset,
                                ge.dn_off,
                                ge.gu_code,
                                ge.dn_code,
                                gmg,
                                gp_off,
                                y_base,
                                cfg.swiglu_limit,
                                allow_expert_fp16,
                            )?;
                            self.scatter_add_gpu_expert(gmg, gp_off)?;
                            gi += 1;
                        }
                    }
                    step_telem.pcie_dma_us = step_telem
                        .pcie_dma_us
                        .saturating_add(t_pcie_loop.elapsed().as_micros() as u64);
                } else if n_gp > 0 {
                    let t_vram_exp = Instant::now();
                    if let Some(base) = vram_base_opt {
                        for gi in 0..n_gp {
                            let eid = self.scratch_gpu_eids[gi];
                            let mg = self.scratch_gpu_counts[eid];
                            let p_off = self.scratch_gpu_offsets[eid];
                            self.scratch_gpu_counts[eid] = 0;
                            let ge = self.vram_experts[base_ml + eid].ok_or_else(|| {
                                format!("missing vram expert entry ml={ml} eid={eid}")
                            })?;
                            if let Some((meta, _)) = self.weights.arena.expert(ml, eid) {
                                step_telem.vram_bytes_moved = step_telem
                                    .vram_bytes_moved
                                    .saturating_add(meta.body_bytes as u64);
                            }
                            self.launch_one_gpu_expert(
                                base,
                                ge.dev_offset,
                                ge.dn_off,
                                ge.gu_code,
                                ge.dn_code,
                                mg,
                                p_off,
                                y_base,
                                cfg.swiglu_limit,
                                allow_expert_fp16,
                            )?;
                            self.scatter_add_gpu_expert(mg, p_off)?;
                        }
                    } else {
                        for &eid in &self.scratch_gpu_eids {
                            self.scratch_gpu_counts[eid] = 0;
                        }
                    }
                    step_telem.gpu_trunk_us = step_telem
                        .gpu_trunk_us
                        .saturating_add(t_vram_exp.elapsed().as_micros() as u64);
                }
            } else {
                if n_pcie > 0 {
                    let t_pcie_first = Instant::now();
                    let first_eid = self.scratch_pcie_eids[0];
                    let first_bytes = self.enqueue_pcie_upload(0, ml, first_eid, false)?;
                    step_telem.pcie_bytes_moved =
                        step_telem.pcie_bytes_moved.saturating_add(first_bytes);
                    if n_pcie > 1 {
                        let second_eid = self.scratch_pcie_eids[1];
                        let second_bytes = self.enqueue_pcie_upload(1, ml, second_eid, false)?;
                        step_telem.pcie_bytes_moved =
                            step_telem.pcie_bytes_moved.saturating_add(second_bytes);
                    }
                    step_telem.pcie_dma_us = step_telem
                        .pcie_dma_us
                        .saturating_add(t_pcie_first.elapsed().as_micros() as u64);
                }
                if n_gp > 0 {
                    let t_vram_exp = Instant::now();
                    if let Some(base) = self.d_vram_experts.as_ref().map(|b| b.as_device_ptr()) {
                        let mut total_res_pairs = self.scratch_m1_eids.len();
                        let mut all_m2_le8 = true;
                        for &(eid, _, _) in &self.scratch_m1_eids {
                            self.scratch_gpu_counts[eid] = 0;
                            if let Some((meta, _)) = self.weights.arena.expert(ml, eid) {
                                step_telem.vram_bytes_moved = step_telem
                                    .vram_bytes_moved
                                    .saturating_add(meta.body_bytes as u64);
                            }
                        }
                        for &(eid, mg, _) in &self.scratch_m2_eids {
                            self.scratch_gpu_counts[eid] = 0;
                            total_res_pairs += mg;
                            if mg > 8 {
                                all_m2_le8 = false;
                            }
                            if let Some((meta, _)) = self.weights.arena.expert(ml, eid) {
                                step_telem.vram_bytes_moved = step_telem
                                    .vram_bytes_moved
                                    .saturating_add(meta.body_bytes as u64);
                            }
                        }
                        if m <= 8
                            && all_m2_le8
                            && 8 + total_res_pairs <= ATTN_SUBCHUNK
                            && (8 + total_res_pairs) * HY4_D * 2 <= self.d_q12.bytes()
                            && self.scratch_m1_eids.len() + self.scratch_m2_eids.len()
                                <= MAX_GPU_MOE_TASKS
                        {
                            self.launch_decode_gpu_experts_batched_soa8(
                                base,
                                ml,
                                m,
                                cfg.swiglu_limit,
                                true,
                            )?;
                            tasks_waited = true;
                        } else {
                            if !self.scratch_m1_eids.is_empty() {
                                self.launch_m1_gpu_experts_batched(
                                    base,
                                    ml,
                                    m,
                                    cfg.swiglu_limit,
                                )?;
                            }
                            let y_base = self.d_y_pairs.as_device_ptr();
                            for gi in 0..self.scratch_m2_eids.len() {
                                let (eid, mg, p_off) = self.scratch_m2_eids[gi];
                                let ge = self.vram_experts[base_ml + eid].ok_or_else(|| {
                                    format!("missing vram expert entry ml={ml} eid={eid}")
                                })?;
                                let y_out = y_base + (p_off * HY4_D * 4) as u64;
                                self.launch_one_gpu_expert(
                                    base,
                                    ge.dev_offset,
                                    ge.dn_off,
                                    ge.gu_code,
                                    ge.dn_code,
                                    mg,
                                    p_off,
                                    y_out,
                                    cfg.swiglu_limit,
                                    allow_expert_fp16,
                                )?;
                            }
                        }
                    } else {
                        for &eid in &self.scratch_gpu_eids {
                            self.scratch_gpu_counts[eid] = 0;
                        }
                    }
                    step_telem.gpu_trunk_us = step_telem
                        .gpu_trunk_us
                        .saturating_add(t_vram_exp.elapsed().as_micros() as u64);
                }
                if n_pcie > 0 {
                    let t_pcie_loop = Instant::now();
                    let y_base = self.d_y_pairs.as_device_ptr();
                    let mut zin_q8_valid = true;
                    for pi in 0..n_pcie {
                        let buf = pi & 1;
                        let eid = self.scratch_pcie_eids[pi];
                        let mg = self.scratch_miss_counts[eid];
                        let p_off = self.scratch_gpu_offsets[eid];
                        self.scratch_miss_counts[eid] = 0;
                        self.stream.wait_event(&self.ev_pcie_ready[buf])?;
                        if let Some((body_bytes, dn_off, gu_code, dn_code)) = self
                            .weights
                            .arena
                            .expert(ml, eid)
                            .map(|(mt, _)| (mt.body_bytes, mt.dn_off, mt.gu_code, mt.dn_code))
                        {
                            let scratch_ptr = self.pcie_scratch_ptr(buf);
                            let y_out = y_base + (p_off * HY4_D * 4) as u64;
                            step_telem.vram_bytes_moved = step_telem
                                .vram_bytes_moved
                                .saturating_add(body_bytes as u64);
                            if mg == 1 {
                                if !zin_q8_valid {
                                    self.quantize_q8_chunk(
                                        self.d_z_in.as_device_ptr(),
                                        HY4_D,
                                        m,
                                        self.moe_hi,
                                    )?;
                                    zin_q8_valid = true;
                                }
                                let tok = self.scratch_gpu_tok_idx[p_off] as usize;
                                self.launch_one_gpu_expert_m1_direct(
                                    scratch_ptr,
                                    0,
                                    dn_off,
                                    gu_code,
                                    dn_code,
                                    tok,
                                    y_out,
                                    cfg.swiglu_limit,
                                )?;
                            } else {
                                self.launch_one_gpu_expert(
                                    scratch_ptr,
                                    0,
                                    dn_off,
                                    gu_code,
                                    dn_code,
                                    mg,
                                    p_off,
                                    y_out,
                                    cfg.swiglu_limit,
                                    allow_expert_fp16,
                                )?;
                                zin_q8_valid = false;
                            }
                            if self.vcache.n_slots > 0
                                && d2d_swaps < self.vcache_max_swaps
                                && self.vcache.remaining_step_swap_budget() > 0
                            {
                                if let Some(ref vram_buf) = self.d_vram_experts {
                                    if let Some(cmd) = self.vcache.try_promote_eid_with_active(
                                        ml,
                                        eid,
                                        &mut self.vram_experts,
                                        body_bytes,
                                        dn_off,
                                        gu_code,
                                        dn_code,
                                        Some(&active_mask),
                                    ) {
                                        vram_buf.copy_from_dev_async(
                                            cmd.dev_offset,
                                            scratch_ptr,
                                            body_bytes,
                                            &self.stream,
                                        )?;
                                        step_telem.vram_bytes_moved = step_telem
                                            .vram_bytes_moved
                                            .saturating_add(body_bytes as u64);
                                        self.pending_d2d_promotes.push(cmd);
                                        d2d_swaps += 1;
                                    }
                                }
                            }
                        }
                        self.ev_pcie_done[buf].record(&self.stream)?;
                        if pi + 2 < n_pcie {
                            let next_eid = self.scratch_pcie_eids[pi + 2];
                            let next_bytes = self.enqueue_pcie_upload(buf, ml, next_eid, false)?;
                            step_telem.pcie_bytes_moved =
                                step_telem.pcie_bytes_moved.saturating_add(next_bytes);
                        }
                    }
                    step_telem.pcie_dma_us = step_telem
                        .pcie_dma_us
                        .saturating_add(t_pcie_loop.elapsed().as_micros() as u64);
                }
            }
            prof.gpu_moe_us += t_gpu_moe.elapsed().as_micros() as u64;

            step_d2d_swaps = step_d2d_swaps.saturating_add(d2d_swaps);
            let rem_swaps = self
                .vcache_max_swaps
                .saturating_sub(d2d_swaps)
                .min(self.vcache.remaining_step_swap_budget());
            if self.vcache.n_slots > 0
                && !is_prefill
                && rem_swaps > 0
                && !self.scratch_layer_misses.is_empty()
            {
                let t_vprom = Instant::now();
                let prom_bytes = self.schedule_vcache_decode_promotes_with_active(
                    ml,
                    rem_swaps,
                    &active_mask,
                )?;
                step_telem.pcie_bytes_moved =
                    step_telem.pcie_bytes_moved.saturating_add(prom_bytes);
                step_telem.pcie_dma_us = step_telem
                    .pcie_dma_us
                    .saturating_add(t_vprom.elapsed().as_micros() as u64);
            }

            if let Some(g) = cpu_gen {
                self.moe_pool.wait_layer(g);
                self.weights
                    .arena
                    .release_layer_mmap_pages(ml, &self.scratch_cpu_eids[..n_pairs]);
                let cpu_us = t_cpu_start.elapsed().as_micros() as u64;
                prof.cpu_moe_us += cpu_us;
                step_telem.cpu_moe_us = step_telem.cpu_moe_us.saturating_add(cpu_us);
            }

            let t_up = Instant::now();
            if use_part_c_graph {
                if total_gpu_pairs == 0 {
                    // SAFETY: h_pos_of holds at least ATTN_SUBCHUNK * HY4_TOPK i32 elements.
                    let pos_of_s = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_pos_of.as_mut_ptr() as *mut i32,
                            n_pairs,
                        )
                    };
                    pos_of_s.fill(-1);
                    self.d_pos_of.upload_async(pos_of_s, &self.stream_d2h)?;
                    step_telem.pcie_bytes_moved = step_telem
                        .pcie_bytes_moved
                        .saturating_add((n_pairs * 4) as u64);
                }
                // SAFETY: h_moe_pair_task holds at least 1 i32 exclusively for has_cpu_flag upload.
                let flag_s = unsafe {
                    core::slice::from_raw_parts_mut(
                        self.h_moe_pair_task.as_mut_ptr() as *mut i32,
                        1,
                    )
                };
                flag_s[0] = if has_cpu { 1 } else { 0 };
                self.d_moe_pair_task.upload_async(flag_s, &self.stream_d2h)?;
                if has_cpu {
                    // SAFETY: wait_layer finished writing h_z_cpu with m * HY4_D f32s.
                    let zcpu_host = unsafe {
                        core::slice::from_raw_parts(self.h_z_cpu.as_ptr() as *const f32, m * HY4_D)
                    };
                    self.d_z_cpu.upload_async(zcpu_host, &self.stream_d2h)?;
                    step_telem.pcie_bytes_moved = step_telem
                        .pcie_bytes_moved
                        .saturating_add((m * HY4_D * 4) as u64);
                }
                self.ev_zcpu_ready.record(&self.stream_d2h)?;
                self.stream.wait_event(&self.ev_zcpu_ready)?;

                let chain_next_a = il + 1 < cfg.n_layers && !self.has_engram_layer(il + 1);
                if has_graph_ready {
                    self.decode_graphs[&graph_key].part_c[il]
                        .as_ref()
                        .ok_or_else(|| format!("missing part_c graph m={m} layer={il}"))?
                        .launch(&self.stream)?;
                } else if let Some(ref mut cs) = capture_set {
                    self.stream.begin_capture()?;
                    self.launch_layer_part_c_decode_graph(il, m, hi)?;
                    if chain_next_a {
                        self.launch_layer_part_a(
                            il + 1,
                            m,
                            max_blocks,
                            hi,
                            fp16_i,
                            kv_q8_i,
                            None,
                            any_sparse_decode,
                        )?;
                    }
                    let g = self.stream.end_capture_instantiate()?;
                    g.launch(&self.stream)?;
                    cs.part_c.push(Some(g));
                }
                if chain_next_a {
                    part_a_merged_until = il + 2;
                }
            } else {
                if has_cpu {
                    if use_f16_zcpu_h2d {
                        // SAFETY: wait_layer finished writing h_z_cpu with m * HY4_D u16 fp16 values.
                        let zcpu_f16_host = unsafe {
                            core::slice::from_raw_parts(
                                self.h_z_cpu.as_ptr() as *const u16,
                                m * HY4_D,
                            )
                        };
                        self.d_z_cpu.upload_async(zcpu_f16_host, &self.stream_d2h)?;
                        self.ev_zcpu_ready.record(&self.stream_d2h)?;
                        self.stream.wait_event(&self.ev_zcpu_ready)?;
                        step_telem.pcie_bytes_moved = step_telem
                            .pcie_bytes_moved
                            .saturating_add((m * HY4_D * 2) as u64);
                    } else {
                        // SAFETY: wait_layer finished writing h_z_cpu with m * HY4_D f32s.
                        let zcpu_host = unsafe {
                            core::slice::from_raw_parts(
                                self.h_z_cpu.as_ptr() as *const f32,
                                m * HY4_D,
                            )
                        };
                        self.d_z_cpu.upload_async(zcpu_host, &self.stream_d2h)?;
                        self.ev_zcpu_ready.record(&self.stream_d2h)?;
                        self.stream.wait_event(&self.ev_zcpu_ready)?;
                        step_telem.pcie_bytes_moved = step_telem
                            .pcie_bytes_moved
                            .saturating_add((m * HY4_D * 4) as u64);
                    }
                }
                if total_gpu_pairs == 0 {
                    if has_cpu && !use_f16_zcpu_h2d {
                        self.d_z_out.copy_from_dev_async(
                            0,
                            self.d_z_cpu.as_device_ptr(),
                            m * HY4_D * 4,
                            &self.stream,
                        )?;
                    } else {
                        let mut n_z = (m * HY4_D) as i32;
                        let mut pzo = self.d_z_out.as_device_ptr();
                        // SAFETY: d_z_out holds m * HY4_D f32 elements within allocated device buffer.
                        unsafe {
                            let mut a: [*mut c_void; 2] = [
                                &mut pzo as *mut _ as *mut c_void,
                                &mut n_z as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_zero_f32.launch(
                                (((m * HY4_D + 255) / 256) as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                        if has_cpu && use_f16_zcpu_h2d {
                            self.launch_add_vec_f16_to_f32(
                                self.d_z_out.as_device_ptr(),
                                self.d_z_cpu.as_device_ptr(),
                                m * HY4_D,
                            )?;
                        }
                    }
                } else if is_prefill {
                    if has_cpu {
                        if use_f16_zcpu_h2d {
                            self.launch_add_vec_f16_to_f32(
                                self.d_z_out.as_device_ptr(),
                                self.d_z_cpu.as_device_ptr(),
                                m * HY4_D,
                            )?;
                        } else {
                            let mut n_add = (m * HY4_D) as i32;
                            let (mut pd, mut ps) = (
                                self.d_z_out.as_device_ptr(),
                                self.d_z_cpu.as_device_ptr(),
                            );
                            // SAFETY: d_z_out and d_z_cpu hold m * HY4_D f32s.
                            unsafe {
                                let mut a: [*mut c_void; 3] = [
                                    &mut pd as *mut _ as *mut c_void,
                                    &mut ps as *mut _ as *mut c_void,
                                    &mut n_add as *mut _ as *mut c_void,
                                ];
                                self.kernels.k_add_vec.launch(
                                    (((m * HY4_D + 255) / 256) as u32, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut a,
                                )?;
                            }
                        }
                    }
                } else {
                    if pos_of_on_d2h && !tasks_waited && !has_cpu {
                        self.ev_tasks_ready.record(&self.stream_d2h)?;
                        self.stream.wait_event(&self.ev_tasks_ready)?;
                    }
                    let (mut pyp, mut ppo, mut pew, mut pcpu, mut pzout) = (
                        self.d_y_pairs.as_device_ptr(),
                        self.d_pos_of.as_device_ptr(),
                        self.d_ew.as_device_ptr(),
                        if has_cpu {
                            self.d_z_cpu.as_device_ptr()
                        } else {
                            0u64
                        },
                        self.d_z_out.as_device_ptr(),
                    );
                    let (mut m_i, mut tk_i, mut d_i) = (m as i32, HY4_TOPK as i32, HY4_D as i32);
                    // SAFETY: expert accumulation pointers cover m x HY4_TOPK x HY4_D within allocated buffers.
                    unsafe {
                        let mut a: [*mut c_void; 8] = [
                            &mut pyp as *mut _ as *mut c_void,
                            &mut ppo as *mut _ as *mut c_void,
                            &mut pew as *mut _ as *mut c_void,
                            &mut pcpu as *mut _ as *mut c_void,
                            &mut pzout as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut tk_i as *mut _ as *mut c_void,
                            &mut d_i as *mut _ as *mut c_void,
                        ];
                        self.kernels.k_expert_accum.launch(
                            (m as u32, ((HY4_D + 255) / 256) as u32, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                }

                if use_hoisted_prefill {
                    self.launch_layer_part_c_hoisted(il, m)?;
                } else {
                    let l_routed_up = self.layers[il]
                        .routed_up
                        .ok_or_else(|| format!("missing routed_up on layer {il}"))?;
                    let l_comb_norm = self.layers[il].combine_norm_ptr;
                    let mut sub0 = 0usize;
                    while sub0 < m {
                        let sub_m = (m - sub0).min(ATTN_SUBCHUNK);
                        self.trunk_linear_t(
                            &l_routed_up,
                            self.d_z_out.as_device_ptr() + (sub0 * HY4_D * 4) as u64,
                            self.f2_ptr(),
                            sub_m,
                            hi,
                        )?;
                        self.launch_hc_post_slice(
                            self.f2_ptr(),
                            self.d_f3m.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64,
                            l_comb_norm,
                            sub0,
                            sub_m,
                        )?;
                        sub0 += sub_m;
                    }
                }
            }
            let up_us = t_up.elapsed().as_micros() as u64;
            prof.up_post_us += up_us;
            step_telem.gpu_trunk_us = step_telem.gpu_trunk_us.saturating_add(up_us);
        }

        if let Some(cs) = capture_set {
            self.decode_graphs.insert(graph_key, cs);
        }

        if self.vcache.n_slots > 0 {
            self.poll_vcache_completions()?;
            if !self.vcache.in_spec_verify() {
                if m >= 16 {
                    self.vcache.advance_step_prefill();
                } else {
                    self.vcache.advance_step_batch(m, distinct_seqs);
                    if m > 8 {
                        self.vcache.set_step_regime(distinct_seqs, true);
                    }
                }
            }
            if m >= 16 && step_d2d_swaps < 64 {
                let t_reb = Instant::now();
                let reb_bytes = self.rebalance_vcache_prefill(m >= ATTN_SUBCHUNK)?;
                step_telem.pcie_bytes_moved =
                    step_telem.pcie_bytes_moved.saturating_add(reb_bytes);
                step_telem.pcie_dma_us = step_telem
                    .pcie_dma_us
                    .saturating_add(t_reb.elapsed().as_micros() as u64);
            }
        }
        prof.vcache_slots = self.vcache.n_slots as u64;
        prof.vcache_promotes_total = self.vcache.promotes_total;

        self.recorded_steps += 1;
        if self.record_profile_path.is_some() && (self.recorded_steps % 200 == 0) {
            let _ = self.flush_expert_profile();
        }
        self.last_step_had_dfly_top_g = any_sparse_decode
            && m <= MAX_LOGIT_ROWS
            && self.gpu_indexer_enabled
            && self.dfly.is_some();
        if let Some((p0, swa_ring)) = contig_prefill {
            if self.dfly.is_some()
                && self.gpu_indexer_enabled
                && p0 + m as i32 > SPARSE_PREFILL_MIN_POS
                && swa_ring >= 0
                && (swa_ring as usize) < self.dfly_top_g_pos.len()
            {
                self.dfly_top_g_pos[swa_ring as usize] = p0 + m as i32 - 1;
            }
        }

        if step.logit_rows.is_empty() {
            let t_sync = Instant::now();
            self.stream.synchronize()?;
            step_telem.gpu_trunk_us = step_telem
                .gpu_trunk_us
                .saturating_add(t_sync.elapsed().as_micros() as u64);
            let step_total_us = t_step.elapsed().as_micros() as u64;
            let accounted_us = step_telem
                .engram_us
                .saturating_add(step_telem.kv_attn_us)
                .saturating_add(step_telem.gpu_trunk_us)
                .saturating_add(step_telem.cpu_moe_us)
                .saturating_add(step_telem.pcie_dma_us);
            step_telem.other_us = step_total_us.saturating_sub(accounted_us);
            self.telemetry.add_assign(&step_telem);
            self.last_profile = prof;
            self.total_profile.add_assign(&prof);
            return Ok(if compact_req.is_some() {
                StepBatchOut::Compact(Vec::new())
            } else {
                StepBatchOut::Full(Vec::new())
            });
        }

        let t_head = Instant::now();
        let n_emit = step.logit_rows.len();
        let full_seq_rows =
            n_emit == m && step.logit_rows.iter().enumerate().all(|(i, &r)| i == r);

        if full_seq_rows && m <= MAX_LOGIT_ROWS {
            if is_graph_size {
                let need_cap = self
                    .decode_graphs
                    .get(&graph_key)
                    .map(|g| g.head.is_none())
                    .unwrap_or(false);
                if need_cap {
                    self.stream.begin_capture()?;
                    self.launch_head_full(self.d_x.as_device_ptr(), m, hi)?;
                    let hg = self.stream.end_capture_instantiate()?;
                    hg.launch(&self.stream)?;
                    if let Some(gs) = self.decode_graphs.get_mut(&graph_key) {
                        gs.head = Some(hg);
                    }
                } else if let Some(ref hg) = self.decode_graphs[&graph_key].head {
                    hg.launch(&self.stream)?;
                } else {
                    self.launch_head_full(self.d_x.as_device_ptr(), m, hi)?;
                }
            } else {
                self.launch_head_full(self.d_x.as_device_ptr(), m, hi)?;
            }
        } else {
            let row_bytes = cfg.hc_mult * cfg.hidden * 4;
            for (out_i, &r) in step.logit_rows.iter().enumerate() {
                self.d_x_logits.copy_from_dev_async(
                    out_i * row_bytes,
                    self.d_x.as_device_ptr() + (r * row_bytes) as u64,
                    row_bytes,
                    &self.stream,
                )?;
            }
            self.launch_head_full(self.d_x_logits.as_device_ptr(), n_emit, hi)?;
        }

        if let Some(ref mut dfly) = self.dfly {
            for (out_i, &r) in step.logit_rows.iter().enumerate() {
                let ring = step.seq_states[r].swa_ring_id;
                if ring < dfly.has_hidden.len() {
                    dfly.d_h_slots.copy_from_dev_async(
                        ring * DFLY_HIDDEN * 4,
                        self.d_cur.as_device_ptr() + (out_i * DFLY_HIDDEN * 4) as u64,
                        DFLY_HIDDEN * 4,
                        &self.stream,
                    )?;
                    dfly.has_hidden[ring] = true;
                }
            }
        }
        if self.last_step_had_dfly_top_g {
            for &r in step.logit_rows {
                self.sync_dfly_top_g_accepted(
                    step.seq_states[r].swa_ring_id,
                    r,
                    (step.positions[r] + 1) as usize,
                )?;
            }
        }

        let (step_out, logit_pcie_bytes) =
            if let Some((row_margins, row_min_counts, row_sampling_opt)) = compact_req
            {
                let max_margin = row_margins.iter().copied().fold(0.0f32, f32::max);
                let cap = if max_margin <= 0.0 {
                    32usize
                } else {
                    COMPACT_LOGITS_DEFAULT_CAP
                };
                if let Some(row_sampling) = row_sampling_opt {
                    let mut inv_temps = [0.0f32; MAX_LOGIT_ROWS];
                    let mut eff_margins = [0.0f32; MAX_LOGIT_ROWS];
                    for row in 0..n_emit {
                        eff_margins[row] = row_margins.get(row).copied().unwrap_or(max_margin);
                        if let Some(sp) = row_sampling.get(row) {
                            if sp.temperature > 0.0 && sp.top_k != 1 {
                                inv_temps[row] = 1.0 / sp.temperature.max(1e-5);
                            }
                        }
                    }
                    let (compact_rows, mut pcie_bytes) = self.download_logits_compact_with_z_pinned(
                        n_emit,
                        &eff_margins[..n_emit],
                        &inv_temps[..n_emit],
                        cap,
                    )?;
                    let mut need_fallback = [false; MAX_LOGIT_ROWS];
                    let mut any_fallback = false;
                    for row in 0..n_emit {
                        let min_cnt = row_min_counts.get(row).copied().unwrap_or(1);
                        let ok = compact_rows[row].as_ref().is_some_and(|(pairs, z)| {
                            if pairs.len() < min_cnt {
                                return false;
                            }
                            if inv_temps[row] <= 0.0 {
                                return true;
                            }
                            row_sampling
                                .get(row)
                                .is_some_and(|sp| compact_row_covers_top_p(pairs, sp, *z))
                        });
                        if !ok {
                            need_fallback[row] = true;
                            any_fallback = true;
                        }
                    }
                    if any_fallback {
                        let h_base = self.h_logits.as_mut_ptr() as *mut f32;
                        for row in 0..n_emit {
                            if need_fallback[row] {
                                // SAFETY: h_logits holds MAX_LOGIT_ROWS * cfg.vocab f32 elements and row < n_emit <= MAX_LOGIT_ROWS.
                                let row_s = unsafe {
                                    core::slice::from_raw_parts_mut(
                                        h_base.add(row * cfg.vocab),
                                        cfg.vocab,
                                    )
                                };
                                self.download_logits_at_async(row * cfg.vocab * 4, row_s)?;
                                pcie_bytes = pcie_bytes.saturating_add((cfg.vocab * 4) as u64);
                            }
                        }
                        self.stream.synchronize()?;
                    }
                    let mut rows_out = Vec::with_capacity(n_emit);
                    for (row, opt_entry) in compact_rows.into_iter().enumerate() {
                        if !need_fallback[row] {
                            if let Some((pairs, sum_exp_all)) = opt_entry {
                                if inv_temps[row] <= 0.0 {
                                    rows_out.push(LogitRow::Compact(pairs));
                                } else {
                                    rows_out.push(LogitRow::CompactWithZ { pairs, sum_exp_all });
                                }
                                continue;
                            }
                        }
                        // SAFETY: stream synchronized; h_logits holds fallback row at row * cfg.vocab.
                        let row_s = unsafe {
                            core::slice::from_raw_parts(
                                (self.h_logits.as_ptr() as *const f32).add(row * cfg.vocab),
                                cfg.vocab,
                            )
                        };
                        rows_out.push(LogitRow::Full(row_s.to_vec()));
                    }
                    (StepBatchOut::Compact(rows_out), pcie_bytes)
                } else {
                    let (compact_rows, mut pcie_bytes) =
                        self.download_logits_compact_pinned(n_emit, max_margin, cap)?;
                    let mut need_fallback = [false; MAX_LOGIT_ROWS];
                    let mut any_fallback = false;
                    for row in 0..n_emit {
                        let min_cnt = row_min_counts.get(row).copied().unwrap_or(1);
                        let ok = compact_rows[row]
                            .as_ref()
                            .is_some_and(|pairs| pairs.len() >= min_cnt);
                        if !ok {
                            need_fallback[row] = true;
                            any_fallback = true;
                        }
                    }
                    if any_fallback {
                        let h_base = self.h_logits.as_mut_ptr() as *mut f32;
                        for row in 0..n_emit {
                            if need_fallback[row] {
                                // SAFETY: h_logits holds MAX_LOGIT_ROWS * cfg.vocab f32 elements and row < n_emit <= MAX_LOGIT_ROWS.
                                let row_s = unsafe {
                                    core::slice::from_raw_parts_mut(
                                        h_base.add(row * cfg.vocab),
                                        cfg.vocab,
                                    )
                                };
                                self.download_logits_at_async(row * cfg.vocab * 4, row_s)?;
                                pcie_bytes = pcie_bytes.saturating_add((cfg.vocab * 4) as u64);
                            }
                        }
                        self.stream.synchronize()?;
                    }
                    let mut rows_out = Vec::with_capacity(n_emit);
                    for (row, opt_pairs) in compact_rows.into_iter().enumerate() {
                        if !need_fallback[row] {
                            if let Some(pairs) = opt_pairs {
                                rows_out.push(LogitRow::Compact(pairs));
                                continue;
                            }
                        }
                        // SAFETY: stream synchronized; h_logits holds fallback row at row * cfg.vocab.
                        let row_s = unsafe {
                            core::slice::from_raw_parts(
                                (self.h_logits.as_ptr() as *const f32).add(row * cfg.vocab),
                                cfg.vocab,
                            )
                        };
                        rows_out.push(LogitRow::Full(row_s.to_vec()));
                    }
                    (StepBatchOut::Compact(rows_out), pcie_bytes)
                }
            } else {
            // SAFETY: h_logits holds MAX_LOGIT_ROWS * cfg.vocab f32 elements and n_emit <= MAX_LOGIT_ROWS.
            let logits_s = unsafe {
                core::slice::from_raw_parts_mut(
                    self.h_logits.as_mut_ptr() as *mut f32,
                    n_emit * cfg.vocab,
                )
            };
            self.download_logits_at_async(0, logits_s)?;
            self.stream.synchronize()?;
            (
                StepBatchOut::Full(logits_s.to_vec()),
                (n_emit * cfg.vocab * 4) as u64,
            )
        };
        let head_us = t_head.elapsed().as_micros() as u64;
        prof.head_us += head_us;
        step_telem.gpu_trunk_us = step_telem.gpu_trunk_us.saturating_add(head_us);
        step_telem.vram_bytes_moved = step_telem
            .vram_bytes_moved
            .saturating_add(self.head.lm_head.bytes as u64);
        step_telem.pcie_bytes_moved = step_telem
            .pcie_bytes_moved
            .saturating_add(logit_pcie_bytes);

        let step_total_us = t_step.elapsed().as_micros() as u64;
        let accounted_us = step_telem
            .engram_us
            .saturating_add(step_telem.kv_attn_us)
            .saturating_add(step_telem.gpu_trunk_us)
            .saturating_add(step_telem.cpu_moe_us)
            .saturating_add(step_telem.pcie_dma_us);
        step_telem.other_us = step_total_us.saturating_sub(accounted_us);
        self.telemetry.add_assign(&step_telem);

        self.last_step_m = m;
        self.last_step_ms = (step_total_us as f32) * 1e-3;
        if !(is_single_spec || is_batched_spec)
            && (1..=VERIFY_COST_MAX_M).contains(&m)
            && step.logit_rows.len() == m
        {
            if let Some(ref mut ctrl) = self.dfly_ctrl {
                if distinct_seqs == 1 {
                    ctrl.observe_single_verify_ms(m, self.last_step_ms);
                } else {
                    ctrl.observe_batched_verify_ms(m, self.last_step_ms);
                }
            }
        }

        self.last_profile = prof;
        self.total_profile.add_assign(&prof);
        Ok(step_out)
    }

    fn launch_argmax_gpu_only(&self, m: usize) -> Result<(), String> {
        let v = self.weights.manifest.config.vocab as i32;
        let (mut pl, mut po, mut v_i, mut m_i) = (
            self.logits_ptr(),
            self.d_argmax.as_device_ptr(),
            v,
            m as i32,
        );
        // SAFETY: aliased logits buffer holds m * v f32s and d_argmax holds m i32s for m <= MAX_LOGIT_ROWS.
        unsafe {
            let mut a: [*mut c_void; 4] = [
                &mut pl as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
            ];
            self.kernels
                .k_argmax
                .launch((m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)
        }
    }

    pub fn argmax_gpu(&self, m: usize) -> Result<Vec<i32>, String> {
        if m == 0 || m > MAX_LOGIT_ROWS {
            return Err(format!("argmax_gpu m={m} out of 1..={MAX_LOGIT_ROWS}"));
        }
        self.launch_argmax_gpu_only(m)?;
        let mut out = vec![0i32; m];
        self.d_argmax.download_at_async(0, &mut out, &self.stream)?;
        self.stream.synchronize()?;
        Ok(out)
    }

    pub(super) fn download_logits_compact_with_z_pinned(
        &mut self,
        n_emit: usize,
        row_margins: &[f32],
        row_inv_temps: &[f32],
        cap: usize,
    ) -> Result<(Vec<Option<(Vec<(usize, f32)>, f64)>>, u64), String> {
        if n_emit == 0 || n_emit > MAX_LOGIT_ROWS || cap == 0 {
            return Ok((vec![None; n_emit], 0));
        }
        assert!(
            row_margins.len() >= n_emit && row_inv_temps.len() >= n_emit,
            "compact_with_z row_margins/row_inv_temps shorter than n_emit={n_emit}"
        );
        let v = self.weights.manifest.config.vocab;
        let n_parts = 32usize;
        let align256 = |n: usize| (n + 255) & !255;
        let pm_bytes = align256(n_emit * n_parts * 4);
        let om_bytes = align256(n_emit * 4);
        let cnt_bytes = align256(n_emit * 4);
        let rm_bytes = align256(n_emit * 4);
        let rit_bytes = align256(n_emit * 4);
        let ids_bytes = align256(n_emit * cap * 4);
        let vals_bytes = align256(n_emit * cap * 4);
        let total_need = pm_bytes + om_bytes + cnt_bytes + rm_bytes + rit_bytes + ids_bytes + vals_bytes;
        if total_need > self.d_kv_b_f32.bytes() {
            return Ok((vec![None; n_emit], 0));
        }
        let base = self.d_kv_b_f32.as_device_ptr();
        let pm_off = 0usize;
        let om_off = pm_bytes;
        let cnt_off = om_off + om_bytes;
        let rm_off = cnt_off + cnt_bytes;
        let rit_off = rm_off + rm_bytes;
        let ids_off = rit_off + rit_bytes;
        let vals_off = ids_off + ids_bytes;

        {
            // SAFETY: h_gpu_tok_w holds at least max_chunk * HY4_TOPK >= 2 * MAX_LOGIT_ROWS f32 elements.
            let stage = unsafe {
                core::slice::from_raw_parts_mut(
                    self.h_gpu_tok_w.as_mut_ptr() as *mut f32,
                    2 * n_emit,
                )
            };
            stage[..n_emit].copy_from_slice(&row_margins[..n_emit]);
            stage[n_emit..2 * n_emit].copy_from_slice(&row_inv_temps[..n_emit]);
            self.d_kv_b_f32
                .upload_at_async(rm_off, &stage[..n_emit], &self.stream)?;
            self.d_kv_b_f32
                .upload_at_async(rit_off, &stage[n_emit..2 * n_emit], &self.stream)?;
        }

        self.launch_hy4_logits_compact_v2(
            self.logits_ptr(),
            base + pm_off as u64,
            base + om_off as u64,
            base + ids_off as u64,
            base + vals_off as u64,
            base + cnt_off as u64,
            self.d_logits_sum_exp.as_device_ptr(),
            base + rm_off as u64,
            base + rit_off as u64,
            v,
            n_emit,
            row_margins[0],
            row_inv_temps[0],
            cap,
            n_parts,
        )?;
        let pcie_bytes = ((2 * n_emit + 2 * n_emit * cap) * 4) as u64;
        let se_bytes = align256(n_emit * 4);
        let host_need = cnt_bytes + se_bytes + ids_bytes + vals_bytes;
        if host_need <= self.h_logits.bytes() {
            let h_ptr = self.h_logits.as_mut_ptr();
            // SAFETY: h_logits holds >= host_need bytes and the 256B-aligned slices are disjoint.
            let (counts_s, se_s, ids_s, vals_s) = unsafe {
                let c = core::slice::from_raw_parts_mut(h_ptr as *mut u32, n_emit);
                let s = core::slice::from_raw_parts_mut(h_ptr.add(cnt_bytes) as *mut f32, n_emit);
                let i = core::slice::from_raw_parts_mut(
                    h_ptr.add(cnt_bytes + se_bytes) as *mut i32,
                    n_emit * cap,
                );
                let f = core::slice::from_raw_parts_mut(
                    h_ptr.add(cnt_bytes + se_bytes + ids_bytes) as *mut f32,
                    n_emit * cap,
                );
                (c, s, i, f)
            };
            self.d_kv_b_f32
                .download_at_async(cnt_off, counts_s, &self.stream)?;
            self.d_logits_sum_exp
                .download_at_async(0, se_s, &self.stream)?;
            self.d_kv_b_f32
                .download_at_async(ids_off, ids_s, &self.stream)?;
            self.d_kv_b_f32
                .download_at_async(vals_off, vals_s, &self.stream)?;
            self.stream.synchronize()?;
            let mut out = Vec::with_capacity(n_emit);
            for row in 0..n_emit {
                let cnt = counts_s[row] as usize;
                let z = se_s[row] as f64;
                if cnt == 0 || cnt > cap || !z.is_finite() {
                    out.push(None);
                } else {
                    let mut pairs = Vec::with_capacity(cnt);
                    let base_i = row * cap;
                    let mut valid = true;
                    for j in 0..cnt {
                        let id = ids_s[base_i + j];
                        if id < 0 || (id as usize) >= v {
                            valid = false;
                            break;
                        }
                        pairs.push((id as usize, vals_s[base_i + j]));
                    }
                    if valid {
                        out.push(Some((pairs, z)));
                    } else {
                        out.push(None);
                    }
                }
            }
            return Ok((out, pcie_bytes));
        }
        let mut counts = vec![0u32; n_emit];
        let mut sum_exps = vec![0.0f32; n_emit];
        let mut ids = vec![0i32; n_emit * cap];
        let mut vals = vec![0.0f32; n_emit * cap];
        self.d_kv_b_f32
            .download_at_async(cnt_off, &mut counts, &self.stream)?;
        self.d_logits_sum_exp
            .download_at_async(0, &mut sum_exps, &self.stream)?;
        self.d_kv_b_f32
            .download_at_async(ids_off, &mut ids, &self.stream)?;
        self.d_kv_b_f32
            .download_at_async(vals_off, &mut vals, &self.stream)?;
        self.stream.synchronize()?;
        let mut out = Vec::with_capacity(n_emit);
        for row in 0..n_emit {
            let cnt = counts[row] as usize;
            let z = sum_exps[row] as f64;
            if cnt == 0 || cnt > cap || !z.is_finite() {
                out.push(None);
            } else {
                let mut pairs = Vec::with_capacity(cnt);
                let base_i = row * cap;
                let mut valid = true;
                for j in 0..cnt {
                    let id = ids[base_i + j];
                    if id < 0 || (id as usize) >= v {
                        valid = false;
                        break;
                    }
                    pairs.push((id as usize, vals[base_i + j]));
                }
                if valid {
                    out.push(Some((pairs, z)));
                } else {
                    out.push(None);
                }
            }
        }
        Ok((out, pcie_bytes))
    }

    pub(super) fn download_logits_compact_pinned(
        &mut self,
        n_emit: usize,
        margin: f32,
        cap: usize,
    ) -> Result<(Vec<Option<Vec<(usize, f32)>>>, u64), String> {
        if n_emit == 0 || n_emit > MAX_LOGIT_ROWS || cap == 0 {
            return Ok((vec![None; n_emit], 0));
        }
        let v = self.weights.manifest.config.vocab;
        let n_parts = 32usize;
        let align256 = |n: usize| (n + 255) & !255;
        let pm_bytes = align256(n_emit * n_parts * 4);
        let om_bytes = align256(n_emit * 4);
        let cnt_bytes = align256(n_emit * 4);
        let ids_bytes = align256(n_emit * cap * 4);
        let vals_bytes = align256(n_emit * cap * 4);
        let total_need = pm_bytes + om_bytes + cnt_bytes + ids_bytes + vals_bytes;
        if total_need > self.d_kv_b_f32.bytes() {
            return Ok((vec![None; n_emit], 0));
        }
        let base = self.d_kv_b_f32.as_device_ptr();
        let pm_off = 0usize;
        let om_off = pm_bytes;
        let cnt_off = om_off + om_bytes;
        let ids_off = cnt_off + cnt_bytes;
        let vals_off = ids_off + ids_bytes;
        self.launch_hy4_logits_compact(
            self.logits_ptr(),
            base + pm_off as u64,
            base + om_off as u64,
            base + ids_off as u64,
            base + vals_off as u64,
            base + cnt_off as u64,
            v,
            n_emit,
            margin,
            cap,
            n_parts,
        )?;
        let pcie_bytes = ((n_emit + 2 * n_emit * cap) * 4) as u64;
        let host_need = cnt_bytes + ids_bytes + vals_bytes;
        if host_need <= self.h_logits.bytes() {
            let h_ptr = self.h_logits.as_mut_ptr();
            // SAFETY: h_logits holds >= host_need bytes and the 256B-aligned slices are disjoint.
            let (counts_s, ids_s, vals_s) = unsafe {
                let c = core::slice::from_raw_parts_mut(h_ptr as *mut u32, n_emit);
                let i = core::slice::from_raw_parts_mut(h_ptr.add(cnt_bytes) as *mut i32, n_emit * cap);
                let f = core::slice::from_raw_parts_mut(
                    h_ptr.add(cnt_bytes + ids_bytes) as *mut f32,
                    n_emit * cap,
                );
                (c, i, f)
            };
            self.d_kv_b_f32
                .download_at_async(cnt_off, counts_s, &self.stream)?;
            self.d_kv_b_f32
                .download_at_async(ids_off, ids_s, &self.stream)?;
            self.d_kv_b_f32
                .download_at_async(vals_off, vals_s, &self.stream)?;
            self.stream.synchronize()?;
            let mut out = Vec::with_capacity(n_emit);
            for row in 0..n_emit {
                let cnt = counts_s[row] as usize;
                if cnt == 0 || cnt > cap {
                    out.push(None);
                } else {
                    let mut pairs = Vec::with_capacity(cnt);
                    let base_i = row * cap;
                    let mut valid = true;
                    for j in 0..cnt {
                        let id = ids_s[base_i + j];
                        if id < 0 || (id as usize) >= v {
                            valid = false;
                            break;
                        }
                        pairs.push((id as usize, vals_s[base_i + j]));
                    }
                    if valid {
                        out.push(Some(pairs));
                    } else {
                        out.push(None);
                    }
                }
            }
            return Ok((out, pcie_bytes));
        }
        let mut counts = vec![0u32; n_emit];
        let mut ids = vec![0i32; n_emit * cap];
        let mut vals = vec![0.0f32; n_emit * cap];
        self.d_kv_b_f32
            .download_at_async(cnt_off, &mut counts, &self.stream)?;
        self.d_kv_b_f32
            .download_at_async(ids_off, &mut ids, &self.stream)?;
        self.d_kv_b_f32
            .download_at_async(vals_off, &mut vals, &self.stream)?;
        self.stream.synchronize()?;
        let mut out = Vec::with_capacity(n_emit);
        for row in 0..n_emit {
            let cnt = counts[row] as usize;
            if cnt == 0 || cnt > cap {
                out.push(None);
            } else {
                let mut pairs = Vec::with_capacity(cnt);
                let base_i = row * cap;
                let mut valid = true;
                for j in 0..cnt {
                    let id = ids[base_i + j];
                    if id < 0 || (id as usize) >= v {
                        valid = false;
                        break;
                    }
                    pairs.push((id as usize, vals[base_i + j]));
                }
                if valid {
                    out.push(Some(pairs));
                } else {
                    out.push(None);
                }
            }
        }
        Ok((out, pcie_bytes))
    }

    #[allow(dead_code)]
    pub(super) fn download_logits_compact(
        &mut self,
        n_emit: usize,
        margin: f32,
        cap: usize,
    ) -> Result<Vec<Option<Vec<(i32, f32)>>>, String> {
        let (rows, _) = self.download_logits_compact_pinned(n_emit, margin, cap)?;
        Ok(rows
            .into_iter()
            .map(|opt| opt.map(|v| v.into_iter().map(|(id, val)| (id as i32, val)).collect()))
            .collect())
    }

    pub fn snapshot_swa_for_spec(&mut self, swa_slots: &[usize]) -> Result<(), String> {
        self.swa_snap_active = false;
        self.swa_snap_n_slots = 0;
        let Some(ref dfly) = self.dfly else {
            return Ok(());
        };
        let n_swa = self.kv_pool.n_swa_layers;
        let n_slots = swa_slots.len().min(DFLY_KMAX);
        if n_slots == 0 {
            return Ok(());
        }
        if n_swa == 0 {
            self.swa_snap_active = true;
            self.swa_snap_n_slots = n_slots;
            return Ok(());
        }
        let t_dfly = Instant::now();
        let slot_bytes = self.kv_pool.dtype.slot_bytes() as i32;
        {
            // SAFETY: h_pos holds at least n_slots <= DFLY_KMAX i32 elements.
            let h_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_pos.as_mut_ptr() as *mut i32, n_slots)
            };
            for (i, &s) in swa_slots[..n_slots].iter().enumerate() {
                h_s[i] = s as i32;
            }
            dfly.d_swa_snap_slots.upload_async(h_s, &self.stream)?;
        }
        let (mut pswa, mut pbak, mut psl) = (
            self.d_swa_kv.as_device_ptr(),
            dfly.d_swa_backup.as_device_ptr(),
            dfly.d_swa_snap_slots.as_device_ptr(),
        );
        let (mut nl_i, mut ns_i, mut lstr, mut sb_i) = (
            n_swa as i32,
            n_slots as i32,
            self.swa_layer_stride,
            slot_bytes,
        );
        // SAFETY: d_swa_kv and d_swa_backup hold n_swa layers x n_slots <= DFLY_KMAX slots.
        unsafe {
            let mut a: [*mut c_void; 7] = [
                &mut pswa as *mut _ as *mut c_void,
                &mut pbak as *mut _ as *mut c_void,
                &mut psl as *mut _ as *mut c_void,
                &mut nl_i as *mut _ as *mut c_void,
                &mut ns_i as *mut _ as *mut c_void,
                &mut lstr as *mut _ as *mut c_void,
                &mut sb_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_swa_snapshot.launch(
                (n_swa as u32, n_slots as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )?;
        }
        self.swa_snap_active = true;
        self.swa_snap_n_slots = n_slots;
        self.telemetry.dfly2_us = self
            .telemetry
            .dfly2_us
            .saturating_add(t_dfly.elapsed().as_micros() as u64);
        Ok(())
    }

    pub fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        all_swa_slots: &[usize],
        rollback_from: usize,
    ) -> Result<(), String> {
        let t_dfly = Instant::now();
        let has_dfly = self.dfly.is_some();
        if let Some(ref mut dfly) = self.dfly {
            let ring = seq.swa_ring_id;
            if ring < dfly.has_hidden.len() {
                dfly.d_h_slots.copy_from_dev_async(
                    ring * DFLY_HIDDEN * 4,
                    self.d_cur.as_device_ptr() + (accepted_row * DFLY_HIDDEN * 4) as u64,
                    DFLY_HIDDEN * 4,
                    &self.stream,
                )?;
                dfly.has_hidden[ring] = true;
            }
            let n_swa = self.kv_pool.n_swa_layers;
            let n_slots = all_swa_slots.len().min(DFLY_KMAX);
            if n_swa > 0 && rollback_from < n_slots {
                let slot_bytes = self.kv_pool.dtype.slot_bytes() as i32;
                let (mut pswa, mut pbak, mut psl) = (
                    self.d_swa_kv.as_device_ptr(),
                    dfly.d_swa_backup.as_device_ptr(),
                    dfly.d_swa_snap_slots.as_device_ptr(),
                );
                let (mut nl_i, mut st_i, mut ns_i, mut lstr, mut sb_i) = (
                    n_swa as i32,
                    rollback_from as i32,
                    n_slots as i32,
                    self.swa_layer_stride,
                    slot_bytes,
                );
                // SAFETY: d_swa_kv and d_swa_backup hold n_swa layers x n_slots <= DFLY_KMAX slots.
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut pswa as *mut _ as *mut c_void,
                        &mut pbak as *mut _ as *mut c_void,
                        &mut psl as *mut _ as *mut c_void,
                        &mut nl_i as *mut _ as *mut c_void,
                        &mut st_i as *mut _ as *mut c_void,
                        &mut ns_i as *mut _ as *mut c_void,
                        &mut lstr as *mut _ as *mut c_void,
                        &mut sb_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_swa_restore.launch(
                        (n_swa as u32, (n_slots - rollback_from) as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        }
        self.sync_dfly_top_g_accepted(seq.swa_ring_id, accepted_row, new_len)?;
        self.kv_pool.rollback_seq(seq, new_len);
        if self.vcache.in_spec_verify() {
            self.vcache.commit_spec_verify(accepted_row);
        }
        self.swa_snap_active = false;
        self.swa_snap_n_slots = 0;
        if has_dfly {
            self.telemetry.dfly2_us = self
                .telemetry
                .dfly2_us
                .saturating_add(t_dfly.elapsed().as_micros() as u64);
        }
        Ok(())
    }

    pub fn finish_batched_spec_slot(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        _swa_slot: usize,
        backup_idx: usize,
        rejected: bool,
    ) -> Result<(), String> {
        let t_dfly = Instant::now();
        let has_dfly = self.dfly.is_some();
        if let Some(ref mut dfly) = self.dfly {
            let ring = seq.swa_ring_id;
            if ring < dfly.has_hidden.len() {
                dfly.d_h_slots.copy_from_dev_async(
                    ring * DFLY_HIDDEN * 4,
                    self.d_cur.as_device_ptr() + (accepted_row * DFLY_HIDDEN * 4) as u64,
                    DFLY_HIDDEN * 4,
                    &self.stream,
                )?;
                dfly.has_hidden[ring] = true;
            }
            let n_swa = self.kv_pool.n_swa_layers;
            let n_slots = self.swa_snap_n_slots.min(DFLY_KMAX);
            if rejected && n_swa > 0 && backup_idx < n_slots {
                let slot_bytes = self.kv_pool.dtype.slot_bytes() as i32;
                let (mut pswa, mut pbak, mut psl) = (
                    self.d_swa_kv.as_device_ptr(),
                    dfly.d_swa_backup.as_device_ptr(),
                    dfly.d_swa_snap_slots.as_device_ptr(),
                );
                let (mut nl_i, mut st_i, mut ns_i, mut lstr, mut sb_i) = (
                    n_swa as i32,
                    backup_idx as i32,
                    n_slots as i32,
                    self.swa_layer_stride,
                    slot_bytes,
                );
                // SAFETY: d_swa_kv and d_swa_backup hold n_swa layers x n_slots <= DFLY_KMAX slots.
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut pswa as *mut _ as *mut c_void,
                        &mut pbak as *mut _ as *mut c_void,
                        &mut psl as *mut _ as *mut c_void,
                        &mut nl_i as *mut _ as *mut c_void,
                        &mut st_i as *mut _ as *mut c_void,
                        &mut ns_i as *mut _ as *mut c_void,
                        &mut lstr as *mut _ as *mut c_void,
                        &mut sb_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_swa_restore.launch(
                        (n_swa as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        }
        self.sync_dfly_top_g_accepted(seq.swa_ring_id, accepted_row, new_len)?;
        self.kv_pool.rollback_seq(seq, new_len);
        if !rejected && accepted_row < 32 {
            self.batched_spec_acc_mask |= 1u32 << (accepted_row as u32);
        }
        if backup_idx < self.batched_slot_meta.len() {
            let (used_suf, ring, conf_1) = self.batched_slot_meta[backup_idx];
            if used_suf {
                if let Some(suf) = self.batched_suffix.get_mut(ring) {
                    suf.observe(1, if rejected { 0 } else { 1 });
                }
            } else {
                if !rejected {
                    self.batched_dfly_accepted_count =
                        self.batched_dfly_accepted_count.saturating_add(1);
                }
                if let Some(ref mut ctrl) = self.dfly_ctrl {
                    ctrl.observe_batched_conf(conf_1, !rejected);
                }
            }
        }
        if has_dfly {
            self.telemetry.dfly2_us = self
                .telemetry
                .dfly2_us
                .saturating_add(t_dfly.elapsed().as_micros() as u64);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish_batched_spec_slot_multi(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        _swa_slots: &[usize],
        backup_start: usize,
        accepted_k: usize,
        drafted_k: usize,
    ) -> Result<(), String> {
        if drafted_k == 0 {
            return Ok(());
        }
        let t_dfly = Instant::now();
        let has_dfly = self.dfly.is_some();
        if let Some(ref mut dfly) = self.dfly {
            let ring = seq.swa_ring_id;
            if ring < dfly.has_hidden.len() {
                dfly.d_h_slots.copy_from_dev_async(
                    ring * DFLY_HIDDEN * 4,
                    self.d_cur.as_device_ptr() + (accepted_row * DFLY_HIDDEN * 4) as u64,
                    DFLY_HIDDEN * 4,
                    &self.stream,
                )?;
                dfly.has_hidden[ring] = true;
            }
            let n_swa = self.kv_pool.n_swa_layers;
            let n_slots = self.swa_snap_n_slots.min(DFLY_KMAX);
            let rej_start = backup_start.saturating_add(accepted_k);
            let rej_end = backup_start.saturating_add(drafted_k).min(n_slots);
            if n_swa > 0 && rej_start < rej_end {
                let slot_bytes = self.kv_pool.dtype.slot_bytes() as i32;
                let (mut pswa, mut pbak, mut psl) = (
                    self.d_swa_kv.as_device_ptr(),
                    dfly.d_swa_backup.as_device_ptr(),
                    dfly.d_swa_snap_slots.as_device_ptr(),
                );
                let (mut nl_i, mut st_i, mut ns_i, mut lstr, mut sb_i) = (
                    n_swa as i32,
                    rej_start as i32,
                    n_slots as i32,
                    self.swa_layer_stride,
                    slot_bytes,
                );
                // SAFETY: d_swa_kv and d_swa_backup hold n_swa layers x n_slots <= DFLY_KMAX slots.
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut pswa as *mut _ as *mut c_void,
                        &mut pbak as *mut _ as *mut c_void,
                        &mut psl as *mut _ as *mut c_void,
                        &mut nl_i as *mut _ as *mut c_void,
                        &mut st_i as *mut _ as *mut c_void,
                        &mut ns_i as *mut _ as *mut c_void,
                        &mut lstr as *mut _ as *mut c_void,
                        &mut sb_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_swa_restore.launch(
                        (n_swa as u32, (rej_end - rej_start) as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        }
        self.sync_dfly_top_g_accepted(seq.swa_ring_id, accepted_row, new_len)?;
        self.kv_pool.rollback_seq(seq, new_len);
        if accepted_k > 0 {
            let first_acc_row = accepted_row.saturating_add(1).saturating_sub(accepted_k);
            for r in first_acc_row..=accepted_row {
                if r < 32 {
                    self.batched_spec_acc_mask |= 1u32 << (r as u32);
                }
            }
        }
        if backup_start < self.batched_slot_meta.len() {
            let (used_suf, ring, conf_1) = self.batched_slot_meta[backup_start];
            if used_suf {
                if let Some(suf) = self.batched_suffix.get_mut(ring) {
                    suf.observe(drafted_k, accepted_k);
                }
            } else {
                self.batched_dfly_accepted_count =
                    self.batched_dfly_accepted_count.saturating_add(accepted_k);
                if let Some(ref mut ctrl) = self.dfly_ctrl {
                    ctrl.observe_batched_conf(conf_1, accepted_k >= 1);
                }
            }
        }
        if has_dfly {
            self.telemetry.dfly2_us = self
                .telemetry
                .dfly2_us
                .saturating_add(t_dfly.elapsed().as_micros() as u64);
        }
        Ok(())
    }

    pub(super) fn on_spec_outcome(&mut self, drafted: usize, accepted: usize, entropy_nats: f32) {
        if self.last_spec_was_batched {
            if self.vcache.in_spec_verify() {
                self.vcache.commit_spec_rows_mask_batch(
                    self.batched_spec_acc_mask,
                    self.batched_spec_base_c.saturating_add(accepted),
                    self.batched_spec_base_c.max(1),
                );
            }
            self.swa_snap_active = false;
            self.swa_snap_n_slots = 0;
            if let Some(ref mut ctrl) = self.dfly_ctrl {
                ctrl.observe_batched_spec_outcome(
                    self.batched_spec_base_c,
                    self.last_step_m,
                    self.last_step_ms,
                    self.dfly_last_draft_ms,
                    self.batched_dfly_drafted_count,
                    accepted,
                );
            }
            if self.batched_dfly_drafted_count > 0 {
                if self.batched_dfly_accepted_count == 0 {
                    self.batched_dfly_zero_streak =
                        self.batched_dfly_zero_streak.saturating_add(1);
                    if self.batched_dfly_zero_streak >= 2 {
                        let sh = self.batched_dfly_zero_streak.saturating_sub(2).min(2);
                        self.batched_dfly_cooldown = (4u32 << sh).min(12);
                    }
                } else {
                    self.batched_dfly_zero_streak = 0;
                    self.batched_dfly_cooldown = 0;
                }
            }
        } else if let Some(ref mut ctrl) = self.dfly_ctrl {
            let n_c = self.dfly_last_n_confs.min(DFLY_KMAX);
            ctrl.observe_step(
                drafted,
                accepted,
                &self.dfly_last_confs[..n_c],
                self.last_step_m,
                self.last_step_ms,
                self.dfly_last_draft_ms,
                entropy_nats,
                self.dfly_last_used_suffix,
            );
        }
    }

    pub(super) fn on_decode_entropy(&mut self, batch_m: usize, entropy_nats: f32) {
        if batch_m == 1 && entropy_nats >= 0.0 {
            if let Some(ref mut ctrl) = self.dfly_ctrl {
                ctrl.entropy_gate.observe_entropy(entropy_nats);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dfly_layer_pre_attn(
        &self,
        d: usize,
        b: usize,
        sb: usize,
        hi: bool,
        fp16_i: i32,
        kv_q8_i: i32,
        theta_sparse: f32,
        pre_q8_ready: bool,
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cfg = self.cfg();
        let dl = &dfly.layers[d];
        let draft_kv_ptr = dfly.d_draft_kv.as_device_ptr() + (d * DFLY_BMAX * sb) as u64;

        let prep_attn = if pre_q8_ready {
            PreparedLinearInput::Q8G64
        } else if b <= 8
            && (DFLY_HIDDEN & 63) == 0
            && dl.q_a.k == DFLY_HIDDEN
            && b * DFLY_HIDDEN * 2 <= self.d_q12.bytes()
        {
            let need_cur = dl.q_a.format == WeightFormat::F32
                || dl.linear_gate.format == WeightFormat::F32
                || dl.kv_a.format == WeightFormat::F32;
            self.launch_rmsnorm_q8(
                dfly.d_h.as_device_ptr(),
                dl.input_norm_ptr,
                if need_cur {
                    self.d_cur.as_device_ptr()
                } else {
                    0u64
                },
                DFLY_HIDDEN,
                b,
                cfg.rms_eps,
                fp16_i,
                hi,
            )?;
            PreparedLinearInput::Q8G64
        } else {
            let (mut px, mut pw, mut po) = (
                dfly.d_h.as_device_ptr(),
                dl.input_norm_ptr,
                self.d_cur.as_device_ptr(),
            );
            let (mut d_i, mut m_i, mut eps, mut fr) =
                (DFLY_HIDDEN as i32, b as i32, cfg.rms_eps, fp16_i);
            // SAFETY: dfly.d_h, input_norm_ptr, and d_cur hold b rows of DFLY_HIDDEN.
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_rmsnorm.launch(
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
            self.prepare_linear_input(self.d_cur.as_device_ptr(), b, dl.q_a.k, hi)?
        };
        let use_fused_qkvg = prep_attn == PreparedLinearInput::Q8G64
            && b >= 1
            && b <= 8
            && dl.q_a.k == dl.kv_a.k
            && dl.q_a.k == dl.linear_gate.k
            && ((dl.q_a.k >> 8) & 3) == 0
            && dl.q_a.n <= 3072
            && dl.kv_a.n <= 3072
            && (dl.linear_gate.n & 15) == 0
            && is_soa8_eligible(dl.q_a.format, dl.q_a.n, dl.q_a.k)
            && is_soa8_eligible(dl.kv_a.format, dl.kv_a.n, dl.kv_a.k)
            && is_soa8_eligible(dl.linear_gate.format, dl.linear_gate.n, dl.linear_gate.k);
        if use_fused_qkvg {
            self.launch_attn_qkvg_soa8(
                dl.q_a.dev_ptr,
                self.d_q_a.as_device_ptr(),
                dl.q_a.n,
                dl.q_a.format,
                dl.kv_a.dev_ptr,
                self.d_kv_a.as_device_ptr(),
                dl.kv_a.n,
                dl.kv_a.format,
                dl.linear_gate.dev_ptr,
                self.d_gate.as_device_ptr(),
                dl.linear_gate.n,
                dl.linear_gate.format,
                dl.q_a.k,
                b,
                hi,
            )?;
        } else {
            self.desc_linear_prepared_t(
                prep_attn,
                &dl.q_a,
                self.d_cur.as_device_ptr(),
                self.d_q_a.as_device_ptr(),
                b,
                hi,
            )?;
            self.desc_linear_prepared_t(
                prep_attn,
                &dl.linear_gate,
                self.d_cur.as_device_ptr(),
                self.d_gate.as_device_ptr(),
                b,
                hi,
            )?;
            self.desc_linear_prepared_t(
                prep_attn,
                &dl.kv_a,
                self.d_cur.as_device_ptr(),
                self.d_kv_a.as_device_ptr(),
                b,
                hi,
            )?;
        }
        if b <= 8
            && dl.q_b.format != WeightFormat::F32
            && (DFLY_Q_LORA & 63) == 0
            && dl.q_b.k == DFLY_Q_LORA
            && b * DFLY_Q_LORA * 2 <= self.d_q12.bytes()
        {
            self.launch_rmsnorm_q8(
                self.d_q_a.as_device_ptr(),
                dl.q_a_norm_ptr,
                0u64,
                DFLY_Q_LORA,
                b,
                cfg.rms_eps,
                fp16_i,
                hi,
            )?;
            self.launch_gemv_q8_prepared(
                dl.q_b.dev_ptr,
                dl.q_b.format,
                dl.q_b.n,
                dl.q_b.k,
                self.d_q_b.as_device_ptr(),
                b,
                hi,
            )?;
        } else {
            {
                let (mut px, mut pw, mut po) = (
                    self.d_q_a.as_device_ptr(),
                    dl.q_a_norm_ptr,
                    self.d_qr.as_device_ptr(),
                );
                let (mut d_i, mut m_i, mut eps, mut fr) =
                    (DFLY_Q_LORA as i32, b as i32, cfg.rms_eps, fp16_i);
                // SAFETY: d_q_a, q_a_norm_ptr, and d_qr hold b rows of DFLY_Q_LORA.
                unsafe {
                    let mut a: [*mut c_void; 7] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_rmsnorm.launch(
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            self.desc_linear_t(
                &dl.q_b,
                self.d_qr.as_device_ptr(),
                self.d_q_b.as_device_ptr(),
                b,
                hi,
            )?;
        }

        {
            let (mut pkva, mut pnw, mut pc, mut psl, mut ppos) = (
                self.d_kv_a.as_device_ptr(),
                dl.kv_a_norm_ptr,
                draft_kv_ptr,
                dfly.d_draft_slots.as_device_ptr(),
                self.d_pos.as_device_ptr(),
            );
            let (mut m_i, mut th, mut eps) = (b as i32, theta_sparse, cfg.rms_eps);
            // SAFETY: draft_kv_ptr and d_draft_slots cover b <= DFLY_BMAX draft KV slots.
            unsafe {
                let mut a: [*mut c_void; 8] = [
                    &mut pkva as *mut _ as *mut c_void,
                    &mut pnw as *mut _ as *mut c_void,
                    &mut pc as *mut _ as *mut c_void,
                    &mut psl as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut th as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                let f = if kv_q8_i != 0 {
                    &self.kernels.k_kv_write_q8
                } else {
                    &self.kernels.k_kv_write_f16
                };
                f.launch((b as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
            }
        }

        let dl_kvb_repacked = dl.kv_b_code != 0
            && dl.kv_b.k == 512
            && (dl.kv_b.n % 448) == 0
            && is_soa8_eligible(dl.kv_b.format, dl.kv_b.n, dl.kv_b.k);
        if dl_kvb_repacked {
            self.launch_mla_prep_q_sk_v2(
                self.d_q_b.as_device_ptr(),
                dl.kv_b.dev_ptr,
                self.d_pos.as_device_ptr(),
                self.d_qa.as_device_ptr(),
                b,
                DFLY_NH,
                theta_sparse,
                fp16_i,
                dl.kv_b_code,
            )?;
        } else {
            let (mut pqb, mut pkvb, mut ppos, mut pqa) = (
                self.d_q_b.as_device_ptr(),
                dl.kv_b.dev_ptr,
                self.d_pos.as_device_ptr(),
                self.d_qa.as_device_ptr(),
            );
            let (mut m_i, mut nh_i, mut th, mut fr, mut cid) =
                (b as i32, DFLY_NH as i32, theta_sparse, fp16_i, dl.kv_b_code);
            // SAFETY: d_q_b, dl.kv_b, d_pos, and d_qa cover b x DFLY_NH MLA queries.
            unsafe {
                let mut a: [*mut c_void; 9] = [
                    &mut pqb as *mut _ as *mut c_void,
                    &mut pkvb as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut pqa as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut th as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                    &mut cid as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_prep_q_sk.launch(
                    (DFLY_NH as u32, 8, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }
        Ok(())
    }

    fn launch_dfly_layer_post_attn(
        &self,
        d: usize,
        b: usize,
        hi: bool,
        fp16_i: i32,
    ) -> Result<bool, String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cfg = self.cfg();
        let dl = &dfly.layers[d];
        let dl_kvb_repacked = dl.kv_b_code != 0
            && dl.kv_b.k == 512
            && (dl.kv_b.n % 448) == 0
            && is_soa8_eligible(dl.kv_b.format, dl.kv_b.n, dl.kv_b.k);

        if b <= 8
            && dl.o_proj.format != WeightFormat::F32
            && dl.o_proj.k == DFLY_NH * 256
            && b * dl.o_proj.k * 2 <= self.d_q12.bytes()
        {
            self.launch_mla_vup_gate_sk_dp4a(
                self.d_ctx.as_device_ptr(),
                dl.kv_b.dev_ptr,
                self.d_gate.as_device_ptr(),
                0u64,
                self.d_q12.as_device_ptr(),
                self.d_ds4.as_device_ptr(),
                DFLY_NH,
                b,
                fp16_i,
                dl.kv_b_code,
                dl_kvb_repacked,
                hi,
                hi,
            )?;
            self.launch_gemv_q8_prepared(
                dl.o_proj.dev_ptr,
                dl.o_proj.format,
                dl.o_proj.n,
                dl.o_proj.k,
                self.d_o_proj.as_device_ptr(),
                b,
                hi,
            )?;
        } else if dl_kvb_repacked {
            self.launch_mla_vup_gate_sk_dp4a(
                self.d_ctx.as_device_ptr(),
                dl.kv_b.dev_ptr,
                self.d_gate.as_device_ptr(),
                self.d_q_b.as_device_ptr(),
                0u64,
                0u64,
                DFLY_NH,
                b,
                fp16_i,
                dl.kv_b_code,
                true,
                hi,
                hi,
            )?;
            self.desc_linear_t(
                &dl.o_proj,
                self.d_q_b.as_device_ptr(),
                self.d_o_proj.as_device_ptr(),
                b,
                hi,
            )?;
        } else {
            let (mut pctx, mut pkvb, mut pgate, mut po) = (
                self.d_ctx.as_device_ptr(),
                dl.kv_b.dev_ptr,
                self.d_gate.as_device_ptr(),
                self.d_q_b.as_device_ptr(),
            );
            let (mut nh_i, mut m_i, mut fr, mut cid) =
                (DFLY_NH as i32, b as i32, fp16_i, dl.kv_b_code);
            // SAFETY: d_ctx, dl.kv_b, d_gate, and d_q_b cover b x DFLY_NH outputs.
            unsafe {
                let mut a: [*mut c_void; 8] = [
                    &mut pctx as *mut _ as *mut c_void,
                    &mut pkvb as *mut _ as *mut c_void,
                    &mut pgate as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                    &mut cid as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_vup_gate_sk.launch(
                    (16, DFLY_NH as u32, 1),
                    (128, 1, 1),
                    (b * 512 * 4) as u32,
                    &self.stream,
                    &mut a,
                )?;
            }
            self.desc_linear_t(
                &dl.o_proj,
                self.d_q_b.as_device_ptr(),
                self.d_o_proj.as_device_ptr(),
                b,
                hi,
            )?;
        }

        let prep_mlp = if b <= 8
            && (DFLY_HIDDEN & 63) == 0
            && dl.mlp_gate.k == DFLY_HIDDEN
            && b * DFLY_HIDDEN * 2 <= self.d_q12.bytes()
        {
            let need_cur =
                dl.mlp_gate.format == WeightFormat::F32 || dl.mlp_up.format == WeightFormat::F32;
            self.launch_dfly_rms_resid_norm_q8(
                dfly.d_h.as_device_ptr(),
                self.d_o_proj.as_device_ptr(),
                dl.post_proj_norm_ptr,
                dl.post_attn_norm_ptr,
                if need_cur {
                    self.d_cur.as_device_ptr()
                } else {
                    0u64
                },
                DFLY_HIDDEN,
                b,
                cfg.rms_eps,
                fp16_i,
                hi,
            )?;
            PreparedLinearInput::Q8G64
        } else {
            {
                let (mut px, mut po, mut pnw) = (
                    dfly.d_h.as_device_ptr(),
                    self.d_o_proj.as_device_ptr(),
                    dl.post_proj_norm_ptr,
                );
                let (mut d_i, mut m_i, mut eps, mut fr) =
                    (DFLY_HIDDEN as i32, b as i32, cfg.rms_eps, fp16_i);
                // SAFETY: dfly.d_h, d_o_proj, and post_proj_norm_ptr cover b rows of DFLY_HIDDEN.
                unsafe {
                    let mut a: [*mut c_void; 7] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut pnw as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dfly_rms_resid.launch(
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            let (mut px, mut pw, mut po) = (
                dfly.d_h.as_device_ptr(),
                dl.post_attn_norm_ptr,
                self.d_cur.as_device_ptr(),
            );
            let (mut d_i, mut m_i, mut eps, mut fr) =
                (DFLY_HIDDEN as i32, b as i32, cfg.rms_eps, fp16_i);
            // SAFETY: dfly.d_h, post_attn_norm_ptr, and d_cur hold b rows of DFLY_HIDDEN.
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_rmsnorm.launch(
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
            self.prepare_linear_input(self.d_cur.as_device_ptr(), b, dl.mlp_gate.k, hi)?
        };
        let out_row_off = if dl.mlp_gate.n > 0 {
            (b * dl.mlp_gate.k + dl.mlp_gate.n - 1) / dl.mlp_gate.n
        } else {
            0
        };
        let use_fused_dfly_mlp = b <= 8
            && prep_mlp == PreparedLinearInput::Q8G64
            && (dl.mlp_gate.n & 63) == 0
            && is_soa8_eligible(dl.mlp_gate.format, dl.mlp_gate.n, dl.mlp_gate.k)
            && is_soa8_eligible(dl.mlp_up.format, dl.mlp_up.n, dl.mlp_up.k)
            && is_soa8_eligible(dl.mlp_down.format, dl.mlp_down.n, dl.mlp_down.k)
            && out_row_off * dl.mlp_gate.n >= b * dl.mlp_gate.k
            && (out_row_off + b) * dl.mlp_gate.n * 2 <= self.d_q12.bytes()
            && (out_row_off + b) * (dl.mlp_gate.n / 64) * 16 <= self.d_ds4.bytes();
        if use_fused_dfly_mlp {
            self.launch_sh_gate_up_swiglu_q8_soa8_mode(
                dl.mlp_gate.dev_ptr,
                dl.mlp_up.dev_ptr,
                dl.mlp_gate.format,
                dl.mlp_up.format,
                dl.mlp_gate.n,
                dl.mlp_gate.k,
                b,
                out_row_off,
                hi,
                true,
            )?;
            self.launch_gemv_soa8_prepared_at(
                dl.mlp_down.dev_ptr,
                dl.mlp_down.format,
                dl.mlp_down.n,
                dl.mlp_down.k,
                self.d_o_proj.as_device_ptr(),
                b,
                hi,
                out_row_off,
            )?;
        } else {
            self.desc_linear_prepared_t(
                prep_mlp,
                &dl.mlp_gate,
                self.d_cur.as_device_ptr(),
                self.mlp_g_ptr(),
                b,
                hi,
            )?;
            self.desc_linear_prepared_t(
                prep_mlp,
                &dl.mlp_up,
                self.d_cur.as_device_ptr(),
                self.mlp_u_ptr(),
                b,
                hi,
            )?;
            {
                let mut n_sw = (b * DFLY_MLP_INTER) as i32;
                let (mut pg, mut pu, mut ph) =
                    (self.mlp_g_ptr(), self.mlp_u_ptr(), self.mlp_h_ptr());
                // SAFETY: aliased mlp_{g,u,h} buffers hold at least b * DFLY_MLP_INTER elements.
                unsafe {
                    let mut a: [*mut c_void; 4] = [
                        &mut pg as *mut _ as *mut c_void,
                        &mut pu as *mut _ as *mut c_void,
                        &mut ph as *mut _ as *mut c_void,
                        &mut n_sw as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_swiglu_unclamped.launch(
                        (((b * DFLY_MLP_INTER + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            self.desc_linear_t(
                &dl.mlp_down,
                self.mlp_h_ptr(),
                self.d_o_proj.as_device_ptr(),
                b,
                hi,
            )?;
        }
        if d + 1 < DFLY_NUM_LAYERS {
            let dl_next = &dfly.layers[d + 1];
            if b <= 8
                && (DFLY_HIDDEN & 63) == 0
                && dl_next.q_a.k == DFLY_HIDDEN
                && b * DFLY_HIDDEN * 2 <= self.d_q12.bytes()
            {
                let next_need_cur = dl_next.q_a.format == WeightFormat::F32
                    || dl_next.linear_gate.format == WeightFormat::F32
                    || dl_next.kv_a.format == WeightFormat::F32;
                self.launch_dfly_add_norm_q8(
                    dfly.d_h.as_device_ptr(),
                    self.d_o_proj.as_device_ptr(),
                    dl_next.input_norm_ptr,
                    if next_need_cur {
                        self.d_cur.as_device_ptr()
                    } else {
                        0u64
                    },
                    DFLY_HIDDEN,
                    b,
                    cfg.rms_eps,
                    fp16_i,
                    hi,
                )?;
                return Ok(true);
            }
            let mut n_add = (b * DFLY_HIDDEN) as i32;
            let (mut pd, mut ps) = (dfly.d_h.as_device_ptr(), self.d_o_proj.as_device_ptr());
            // SAFETY: dfly.d_h and d_o_proj hold b * DFLY_HIDDEN f32 elements.
            unsafe {
                let mut a: [*mut c_void; 3] = [
                    &mut pd as *mut _ as *mut c_void,
                    &mut ps as *mut _ as *mut c_void,
                    &mut n_add as *mut _ as *mut c_void,
                ];
                self.kernels.k_add_vec.launch(
                    (((b * DFLY_HIDDEN + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
            return Ok(false);
        }
        self.launch_dfly_add_final_norm(
            dfly.d_h.as_device_ptr(),
            self.d_o_proj.as_device_ptr(),
            dfly.final_norm_ptr,
            dfly.d_hf.as_device_ptr(),
            DFLY_HIDDEN,
            b,
            cfg.rms_eps,
            fp16_i,
        )?;
        Ok(false)
    }

    fn launch_dfly_topn_from_logits(&self, k_req: usize, cand_n: usize) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cfg = self.cfg();
        if k_req == 0 || cand_n == 0 {
            return Ok(());
        }
        let align256 = |n: usize| (n + 255) & !255;
        let eq_cap = 4096usize;
        let hist_bytes = align256(k_req * 2048 * 4);
        let meta_bytes = align256(k_req * 4 * 4);
        let eq_bytes = align256(k_req * eq_cap * 4);
        if hist_bytes + meta_bytes + 2 * eq_bytes <= self.d_kv_b_f32.bytes() {
            let base = self.d_kv_b_f32.as_device_ptr();
            let g_hist = base;
            let g_meta = base + hist_bytes as u64;
            let eq_ords = g_meta + meta_bytes as u64;
            let eq_ids = eq_ords + eq_bytes as u64;
            let mut p_zero = g_hist;
            let mut n_zero = (k_req * 2048) as i32;
            // SAFETY: g_hist inside d_kv_b_f32 holds k_req * 2048 32-bit histogram bins.
            unsafe {
                let mut az: [*mut c_void; 2] = [
                    &mut p_zero as *mut _ as *mut c_void,
                    &mut n_zero as *mut _ as *mut c_void,
                ];
                self.kernels.k_zero_f32.launch(
                    (((k_req * 2048 + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut az,
                )?;
            }
            self.launch_dfly_topn_v2(
                self.logits_ptr(),
                dfly.d_cand.as_device_ptr(),
                g_hist,
                g_meta,
                eq_ords,
                eq_ids,
                cfg.vocab,
                k_req,
                cand_n,
                eq_cap,
                32,
            )?;
        } else {
            let (mut plog, mut pcand) = (self.logits_ptr(), dfly.d_cand.as_device_ptr());
            let (mut v_i, mut k_i, mut n_i) = (cfg.vocab as i32, k_req as i32, cand_n as i32);
            // SAFETY: aliased logits holds k_req * vocab f32s and dfly.d_cand holds k_req * cand_n i32s.
            unsafe {
                let mut a: [*mut c_void; 5] = [
                    &mut plog as *mut _ as *mut c_void,
                    &mut pcand as *mut _ as *mut c_void,
                    &mut v_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_dfly_topn.launch(
                    (k_req as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }
        Ok(())
    }

    fn launch_dfly_topn_only(&self, k_req: usize, cand_n: usize, hi: bool) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        if k_req == 0 || cand_n == 0 {
            return Ok(());
        }
        let hf_draft_ptr = dfly.d_hf.as_device_ptr() + (DFLY_HIDDEN * 4) as u64;
        self.trunk_linear_t(
            &self.head.lm_head,
            hf_draft_ptr,
            self.logits_ptr(),
            k_req,
            hi,
        )?;
        self.launch_dfly_topn_from_logits(k_req, cand_n)
    }

    fn launch_dfly_mtp_fuse(&self, b: usize, hi: bool, fp16_i: i32) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cfg = self.cfg();
        {
            let (mut pw, mut pids, mut pout) = (
                self.head.embed_ptr,
                self.d_ids.as_device_ptr(),
                dfly.d_h.as_device_ptr(),
            );
            let (mut m_i, mut hid_i) = (b as i32, DFLY_HIDDEN as i32);
            // SAFETY: embed_ptr, d_ids, and dfly.d_h hold b <= DFLY_BMAX rows of DFLY_HIDDEN.
            unsafe {
                let mut a: [*mut c_void; 5] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut pids as *mut _ as *mut c_void,
                    &mut pout as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut hid_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_embed_s8k.launch(
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }
        let need_mtp_hcin = dfly.mtp_eh_proj.format == WeightFormat::F32;
        self.launch_dfly_mtp_prep_q8_batched(
            dfly.d_h.as_device_ptr(),
            dfly.d_h_slots.as_device_ptr(),
            self.d_swa_rings.as_device_ptr(),
            dfly.mtp_enorm_ptr,
            dfly.mtp_hnorm_ptr,
            if need_mtp_hcin {
                dfly.d_hcin.as_device_ptr()
            } else {
                0u64
            },
            DFLY_HIDDEN,
            b,
            1,
            cfg.rms_eps,
            fp16_i,
            hi,
        )?;
        self.desc_linear_prepared_t(
            if need_mtp_hcin {
                PreparedLinearInput::Raw
            } else {
                PreparedLinearInput::Q8G64
            },
            &dfly.mtp_eh_proj,
            dfly.d_hcin.as_device_ptr(),
            self.d_cur.as_device_ptr(),
            1,
            hi,
        )?;
        self.launch_dfly_mtp_add_batched(
            dfly.d_h.as_device_ptr(),
            dfly.mtp_gate_ptr,
            self.d_cur.as_device_ptr(),
            DFLY_HIDDEN,
            b,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dfly_hc_mlp_rows(
        &self,
        prep_hc: PreparedLinearInput,
        n_rows: usize,
        hi: bool,
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let hc_out_off = if dfly.hc_gate.n > 0 {
            (n_rows * dfly.hc_gate.k + dfly.hc_gate.n - 1) / dfly.hc_gate.n
        } else {
            0
        };
        let use_fused_hc_mlp = n_rows <= 8
            && prep_hc == PreparedLinearInput::Q8G64
            && (dfly.hc_gate.n & 63) == 0
            && is_soa8_eligible(dfly.hc_gate.format, dfly.hc_gate.n, dfly.hc_gate.k)
            && is_soa8_eligible(dfly.hc_up.format, dfly.hc_up.n, dfly.hc_up.k)
            && is_soa8_eligible(dfly.hc_down.format, dfly.hc_down.n, dfly.hc_down.k)
            && hc_out_off * dfly.hc_gate.n >= n_rows * dfly.hc_gate.k
            && (hc_out_off + n_rows) * dfly.hc_gate.n * 2 <= self.d_q12.bytes()
            && (hc_out_off + n_rows) * (dfly.hc_gate.n / 64) * 16 <= self.d_ds4.bytes();
        if use_fused_hc_mlp {
            self.launch_sh_gate_up_swiglu_q8_soa8(
                dfly.hc_gate.dev_ptr,
                dfly.hc_up.dev_ptr,
                dfly.hc_gate.format,
                dfly.hc_up.format,
                dfly.hc_gate.n,
                dfly.hc_gate.k,
                n_rows,
                hc_out_off,
                hi,
            )?;
            self.launch_gemv_soa8_prepared_at(
                dfly.hc_down.dev_ptr,
                dfly.hc_down.format,
                dfly.hc_down.n,
                dfly.hc_down.k,
                self.d_o_proj.as_device_ptr(),
                n_rows,
                hi,
                hc_out_off,
            )?;
        } else {
            self.desc_linear_prepared_t(
                prep_hc,
                &dfly.hc_gate,
                dfly.d_hcin.as_device_ptr(),
                self.mlp_g_ptr(),
                n_rows,
                hi,
            )?;
            self.desc_linear_prepared_t(
                prep_hc,
                &dfly.hc_up,
                dfly.d_hcin.as_device_ptr(),
                self.mlp_u_ptr(),
                n_rows,
                hi,
            )?;
            {
                let mut n_sw = (n_rows * DFLY_HIDDEN) as i32;
                let (mut pg, mut pu, mut ph) =
                    (self.mlp_g_ptr(), self.mlp_u_ptr(), self.mlp_h_ptr());
                // SAFETY: aliased mlp_{g,u,h} buffers hold at least n_rows * DFLY_HIDDEN elements.
                unsafe {
                    let mut a: [*mut c_void; 4] = [
                        &mut pg as *mut _ as *mut c_void,
                        &mut pu as *mut _ as *mut c_void,
                        &mut ph as *mut _ as *mut c_void,
                        &mut n_sw as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_swiglu_unclamped.launch(
                        (((n_rows * DFLY_HIDDEN + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            self.desc_linear_t(
                &dfly.hc_down,
                self.mlp_h_ptr(),
                self.d_o_proj.as_device_ptr(),
                n_rows,
                hi,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dfly_hc_step(
        &self,
        j: usize,
        check_conf: bool,
        cand_n: usize,
        lm_code_opt: Option<i32>,
        hi: bool,
        fp16_i: i32,
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cfg = self.cfg();
        let use_fused_hc = (DFLY_HIDDEN & 255) == 0
            && dfly.hc_gate.k == 2 * DFLY_HIDDEN
            && 2 * DFLY_HIDDEN * 2 <= self.d_q12.bytes();
        if use_fused_hc {
            let need_hcin =
                dfly.hc_gate.format == WeightFormat::F32 || dfly.hc_up.format == WeightFormat::F32;
            self.launch_dfly_hc_prep_q8(
                self.head.embed_ptr,
                self.d_ids.as_device_ptr(),
                dfly.d_hf.as_device_ptr(),
                1,
                j,
                dfly.hc_hidden_norm_ptr,
                dfly.hc_embed_norm_ptr,
                if need_hcin {
                    dfly.d_hcin.as_device_ptr()
                } else {
                    0u64
                },
                DFLY_HIDDEN,
                1,
                cfg.rms_eps,
                fp16_i,
                hi,
            )?;
            let prep_hc = if need_hcin {
                PreparedLinearInput::Raw
            } else {
                PreparedLinearInput::Q8G64
            };
            self.launch_dfly_hc_mlp_rows(prep_hc, 1, hi)?;
            self.launch_dfly_hcorr_conf(
                dfly.d_hf.as_device_ptr(),
                1,
                j,
                self.d_o_proj.as_device_ptr(),
                dfly.conf_w_ptr,
                dfly.conf_b_ptr,
                dfly.d_hcorr.as_device_ptr(),
                dfly.d_conf.as_device_ptr(),
                DFLY_HIDDEN,
                1,
                check_conf,
            )?;
        } else {
            {
                let (mut pw, mut pids, mut pout) = (
                    self.head.embed_ptr,
                    self.d_ids.as_device_ptr(),
                    dfly.d_ec.as_device_ptr(),
                );
                let (mut m_i, mut hid_i) = (1i32, DFLY_HIDDEN as i32);
                // SAFETY: embed_ptr, d_ids, and dfly.d_ec hold 1 row of DFLY_HIDDEN.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut pids as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut hid_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_embed_s8k.launch(
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            let hfj_ptr = dfly.d_hf.as_device_ptr() + (j * DFLY_HIDDEN * 4) as u64;
            {
                let (mut px, mut pw, mut po) =
                    (hfj_ptr, dfly.hc_hidden_norm_ptr, dfly.d_hcin.as_device_ptr());
                let (mut d_i, mut m_i, mut eps, mut fr) =
                    (DFLY_HIDDEN as i32, 1i32, cfg.rms_eps, fp16_i);
                // SAFETY: hfj_ptr, hc_hidden_norm_ptr, and first half of d_hcin hold DFLY_HIDDEN elements.
                unsafe {
                    let mut a: [*mut c_void; 7] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels
                        .k_rmsnorm
                        .launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
                }
                let (mut pe, mut pew, mut po2) = (
                    dfly.d_ec.as_device_ptr(),
                    dfly.hc_embed_norm_ptr,
                    dfly.d_hcin.as_device_ptr() + (DFLY_HIDDEN * 4) as u64,
                );
                // SAFETY: dfly.d_ec, hc_embed_norm_ptr, and second half of d_hcin hold DFLY_HIDDEN elements.
                unsafe {
                    let mut a: [*mut c_void; 7] = [
                        &mut pe as *mut _ as *mut c_void,
                        &mut pew as *mut _ as *mut c_void,
                        &mut po2 as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels
                        .k_rmsnorm
                        .launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
                }
            }
            let prep_hc =
                self.prepare_linear_input(dfly.d_hcin.as_device_ptr(), 1, dfly.hc_gate.k, hi)?;
            self.launch_dfly_hc_mlp_rows(prep_hc, 1, hi)?;
            dfly.d_hcorr
                .copy_from_dev_async(0, hfj_ptr, DFLY_HIDDEN * 4, &self.stream)?;
            {
                let mut n_add = DFLY_HIDDEN as i32;
                let (mut pd, mut ps) = (dfly.d_hcorr.as_device_ptr(), self.d_o_proj.as_device_ptr());
                // SAFETY: dfly.d_hcorr and d_o_proj hold DFLY_HIDDEN f32 elements.
                unsafe {
                    let mut a: [*mut c_void; 3] = [
                        &mut pd as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                        &mut n_add as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_add_vec.launch(
                        (((DFLY_HIDDEN + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            if check_conf {
                let (mut phc, mut pw, mut pb, mut po) = (
                    dfly.d_hcorr.as_device_ptr(),
                    dfly.conf_w_ptr,
                    dfly.conf_b_ptr,
                    dfly.d_conf.as_device_ptr(),
                );
                let mut d_i = DFLY_HIDDEN as i32;
                // SAFETY: dfly.d_hcorr, conf_w/b, and dfly.d_conf are valid device allocations.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut phc as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dfly_conf_score.launch(
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        }
        if let Some(lm_code_i) = lm_code_opt.filter(|_| cand_n > 0) {
            self.launch_dfly_cand_score_only(j, cand_n, lm_code_i, hi)?;
        }
        Ok(())
    }

    fn launch_dfly_cand_score_only(
        &self,
        j: usize,
        cand_n: usize,
        lm_code_i: i32,
        hi: bool,
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cand_off = (j - 1) * cand_n * 4;
        let lm_is_soa8 = is_soa8_eligible(
            self.head.lm_head.format,
            self.head.lm_head.n,
            self.head.lm_head.k,
        );
        if lm_code_i != 0 {
            self.launch_dfly_cand_score_dp4a(
                self.head.lm_head.dev_ptr,
                dfly.d_cand.as_device_ptr() + cand_off as u64,
                dfly.d_hcorr.as_device_ptr(),
                dfly.d_cscore.as_device_ptr(),
                cand_n,
                DFLY_HIDDEN,
                lm_code_i,
                lm_is_soa8,
                hi,
            )
        } else {
            let (mut pw, mut pcand, mut px, mut pout) = (
                self.head.lm_head.dev_ptr,
                dfly.d_cand.as_device_ptr() + cand_off as u64,
                dfly.d_hcorr.as_device_ptr(),
                dfly.d_cscore.as_device_ptr(),
            );
            let (mut n_i, mut hid_i, mut cid_i) = (cand_n as i32, DFLY_HIDDEN as i32, lm_code_i);
            // SAFETY: F32 lm_head, dfly.d_cand slice, dfly.d_hcorr, and dfly.d_cscore hold cand_n candidates.
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut pcand as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut pout as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut hid_i as *mut _ as *mut c_void,
                    &mut cid_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_dfly_cand_score.launch(
                    (((cand_n + 7) / 8) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )
            }
        }
    }

    pub(super) fn launch_dfly_hc_conf_only(
        &self,
        j: usize,
        hi: bool,
        fp16_i: i32,
    ) -> Result<(), String> {
        self.launch_dfly_hc_step(j, true, 0, None, hi, fp16_i)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dfly_body_j1(
        &self,
        b: usize,
        sb: usize,
        hi: bool,
        fp16_i: i32,
        kv_q8_i: i32,
        theta_sparse: f32,
        use_sparse: bool,
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        self.launch_dfly_mtp_fuse(b, hi, fp16_i)?;
        let mut pre_q8_ready = false;
        for d in 0..DFLY_NUM_LAYERS {
            let dl = &dfly.layers[d];
            let target_kv_ptr = self.layers[DFLY_TARGET_KV_LAYERS[d]].kv_cache_ptr;
            let draft_kv_ptr = dfly.d_draft_kv.as_device_ptr() + (d * DFLY_BMAX * sb) as u64;
            self.launch_dfly_layer_pre_attn(
                d,
                b,
                sb,
                hi,
                fp16_i,
                kv_q8_i,
                theta_sparse,
                pre_q8_ready,
            )?;
            if DFLY_NH >= 16 && (DFLY_NH & 15) == 0 && (kv_q8_i != 0 || fp16_i != 0) {
                let want_splits = 8usize;
                if use_sparse && self.gpu_indexer_enabled {
                    let top_g_ptr = self.d_dfly_active_top_g.as_device_ptr()
                        + (d * 4 * self.dfly_top_g_stride * 4) as u64;
                    self.launch_dfly_paged_attn_sparse_tc(
                        self.d_qa.as_device_ptr(),
                        target_kv_ptr,
                        draft_kv_ptr,
                        dl.sinks_ptr,
                        self.d_ctx.as_device_ptr(),
                        self.d_block_tables.as_device_ptr(),
                        top_g_ptr,
                        self.d_dfly_active_top_g_pos.as_device_ptr(),
                        self.d_pos.as_device_ptr(),
                        kv_q8_i,
                        fp16_i,
                        DFLY_NH,
                        b,
                        want_splits,
                    )?;
                } else {
                    self.launch_dfly_paged_attn_tc(
                        self.d_qa.as_device_ptr(),
                        target_kv_ptr,
                        draft_kv_ptr,
                        dl.sinks_ptr,
                        self.d_ctx.as_device_ptr(),
                        self.d_block_tables.as_device_ptr(),
                        self.d_pos.as_device_ptr(),
                        kv_q8_i,
                        fp16_i,
                        DFLY_NH,
                        b,
                        want_splits,
                    )?;
                }
            } else {
                let (mut pqa, mut ptc, mut pdc, mut ps, mut pctx, mut pbt, mut ppos) = (
                    self.d_qa.as_device_ptr(),
                    target_kv_ptr,
                    draft_kv_ptr,
                    dl.sinks_ptr,
                    self.d_ctx.as_device_ptr(),
                    self.d_block_tables.as_device_ptr(),
                    self.d_pos.as_device_ptr(),
                );
                let (mut bs_i, mut kq8_i, mut fr, mut nh_i, mut b_i) = (
                    KV_BLOCK_SIZE as i32,
                    kv_q8_i,
                    fp16_i,
                    DFLY_NH as i32,
                    b as i32,
                );
                // SAFETY: target_kv_ptr, draft_kv_ptr, block table, d_pos, and d_ctx match reserved KV and b x DFLY_NH.
                unsafe {
                    let mut a: [*mut c_void; 12] = [
                        &mut pqa as *mut _ as *mut c_void,
                        &mut ptc as *mut _ as *mut c_void,
                        &mut pdc as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                        &mut pctx as *mut _ as *mut c_void,
                        &mut pbt as *mut _ as *mut c_void,
                        &mut bs_i as *mut _ as *mut c_void,
                        &mut ppos as *mut _ as *mut c_void,
                        &mut kq8_i as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut b_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dfly_paged_attn.launch(
                        (DFLY_NH as u32, b as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            pre_q8_ready = self.launch_dfly_layer_post_attn(d, b, hi, fp16_i)?;
        }
        self.launch_dfly_hc_conf_only(1, hi, fp16_i)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dfly_batch_k1_body(
        &self,
        n_req: usize,
        max_blocks: usize,
        sb: usize,
        hi: bool,
        fp16_i: i32,
        kv_q8_i: i32,
        theta_sparse: f32,
        use_sparse: bool,
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cfg = self.cfg();
        let b = n_req * 2;
        {
            let (mut pw, mut pids, mut pout) = (
                self.head.embed_ptr,
                self.d_ids.as_device_ptr(),
                dfly.d_h.as_device_ptr(),
            );
            let (mut m_i, mut hid_i) = (b as i32, DFLY_HIDDEN as i32);
            // SAFETY: embed_ptr, d_ids, and dfly.d_h hold b <= DFLY_BMAX rows of DFLY_HIDDEN.
            unsafe {
                let mut a: [*mut c_void; 5] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut pids as *mut _ as *mut c_void,
                    &mut pout as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut hid_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_embed_s8k.launch(
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }
        let need_mtp_hcin = dfly.mtp_eh_proj.format == WeightFormat::F32;
        self.launch_dfly_mtp_prep_q8_batched(
            dfly.d_h.as_device_ptr(),
            dfly.d_h_slots.as_device_ptr(),
            self.d_swa_rings.as_device_ptr(),
            dfly.mtp_enorm_ptr,
            dfly.mtp_hnorm_ptr,
            if need_mtp_hcin {
                dfly.d_hcin.as_device_ptr()
            } else {
                0u64
            },
            DFLY_HIDDEN,
            2,
            n_req,
            cfg.rms_eps,
            fp16_i,
            hi,
        )?;
        self.desc_linear_prepared_t(
            if need_mtp_hcin {
                PreparedLinearInput::Raw
            } else {
                PreparedLinearInput::Q8G64
            },
            &dfly.mtp_eh_proj,
            dfly.d_hcin.as_device_ptr(),
            self.d_cur.as_device_ptr(),
            n_req,
            hi,
        )?;
        self.launch_dfly_mtp_add_batched(
            dfly.d_h.as_device_ptr(),
            dfly.mtp_gate_ptr,
            self.d_cur.as_device_ptr(),
            DFLY_HIDDEN,
            2,
            n_req,
        )?;
        let want_splits = if b >= 6 { 4usize } else { 8usize };
        let mut pre_q8_ready = false;
        for d in 0..DFLY_NUM_LAYERS {
            let dl = &dfly.layers[d];
            let target_kv_ptr = self.layers[DFLY_TARGET_KV_LAYERS[d]].kv_cache_ptr;
            let draft_kv_ptr = dfly.d_draft_kv.as_device_ptr() + (d * DFLY_BMAX * sb) as u64;
            self.launch_dfly_layer_pre_attn(
                d,
                b,
                sb,
                hi,
                fp16_i,
                kv_q8_i,
                theta_sparse,
                pre_q8_ready,
            )?;
            if use_sparse && self.gpu_indexer_enabled {
                let top_g_ptr = self.d_dfly_active_top_g.as_device_ptr()
                    + (d * 4 * self.dfly_top_g_stride * 4) as u64;
                self.launch_dfly_batch_k1_paged_attn_sparse_tc(
                    self.d_qa.as_device_ptr(),
                    target_kv_ptr,
                    draft_kv_ptr,
                    dl.sinks_ptr,
                    self.d_ctx.as_device_ptr(),
                    self.d_block_tables.as_device_ptr(),
                    top_g_ptr,
                    self.d_dfly_active_top_g_pos.as_device_ptr(),
                    max_blocks,
                    self.d_seq_lens.as_device_ptr(),
                    kv_q8_i,
                    fp16_i,
                    DFLY_NH,
                    b,
                    want_splits,
                )?;
            } else {
                self.launch_dfly_batch_k1_paged_attn_tc(
                    self.d_qa.as_device_ptr(),
                    target_kv_ptr,
                    draft_kv_ptr,
                    dl.sinks_ptr,
                    self.d_ctx.as_device_ptr(),
                    self.d_block_tables.as_device_ptr(),
                    max_blocks,
                    self.d_seq_lens.as_device_ptr(),
                    kv_q8_i,
                    fp16_i,
                    DFLY_NH,
                    b,
                    want_splits,
                )?;
            }
            pre_q8_ready = self.launch_dfly_layer_post_attn(d, b, hi, fp16_i)?;
        }
        let need_hc_hcin =
            dfly.hc_gate.format == WeightFormat::F32 || dfly.hc_up.format == WeightFormat::F32;
        self.launch_dfly_hc_prep_q8(
            self.head.embed_ptr,
            self.d_phys_dsa.as_device_ptr(),
            dfly.d_hf.as_device_ptr(),
            2,
            1,
            dfly.hc_hidden_norm_ptr,
            dfly.hc_embed_norm_ptr,
            if need_hc_hcin {
                dfly.d_hcin.as_device_ptr()
            } else {
                0u64
            },
            DFLY_HIDDEN,
            n_req,
            cfg.rms_eps,
            fp16_i,
            hi,
        )?;
        self.launch_dfly_hc_mlp_rows(
            if need_hc_hcin {
                PreparedLinearInput::Raw
            } else {
                PreparedLinearInput::Q8G64
            },
            n_req,
            hi,
        )?;
        self.launch_dfly_hcorr_conf(
            dfly.d_hf.as_device_ptr(),
            2,
            1,
            self.d_o_proj.as_device_ptr(),
            dfly.conf_w_ptr,
            dfly.conf_b_ptr,
            dfly.d_hcorr.as_device_ptr(),
            dfly.d_conf.as_device_ptr(),
            DFLY_HIDDEN,
            n_req,
            true,
        )
    }

    fn launch_dfly_hcorr_post_greedy(&self, hi: bool) -> Result<(), String> {
        let hcorr_ptr = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?
            .d_hcorr
            .as_device_ptr();
        self.trunk_linear_t(&self.head.lm_head, hcorr_ptr, self.logits_ptr(), 1, hi)?;
        self.launch_argmax_gpu_only(1)
    }

    fn launch_dfly_hcorr_post_topn(&self, cand_n: usize, hi: bool) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let vocab = self.weights.manifest.config.vocab;
        self.trunk_linear_t(
            &self.head.lm_head,
            dfly.d_hcorr.as_device_ptr(),
            self.logits_ptr(),
            1,
            hi,
        )?;
        self.launch_dfly_topn_from_logits(1, cand_n)?;
        self.launch_dfly_gather_topn_scores(
            self.logits_ptr(),
            dfly.d_cand.as_device_ptr(),
            dfly.d_cscore.as_device_ptr(),
            vocab,
            1,
            cand_n,
        )
    }

    fn sample_dfly_from_hcorr(
        &mut self,
        sampling: &SamplingParams,
        rng_state: &mut u64,
        hi: bool,
    ) -> Result<(DraftCandidate, u64), String> {
        let vocab = self.weights.manifest.config.vocab;
        let lm_reads = self.head.lm_head.bytes as u64;
        let greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        let cand = if greedy {
            let key = 151usize;
            if self.use_cuda_graphs && self.dfly_topn_graphs.contains_key(&key) {
                self.dfly_topn_graphs[&key].launch(&self.stream)?;
            } else if self.use_cuda_graphs {
                self.stream.begin_capture()?;
                self.launch_dfly_hcorr_post_greedy(hi)?;
                let g = self.stream.end_capture_instantiate()?;
                g.launch(&self.stream)?;
                self.dfly_topn_graphs.insert(key, g);
            } else {
                self.launch_dfly_hcorr_post_greedy(hi)?;
            }
            let mut tok = [0i32; 1];
            self.d_argmax.download_at_async(0, &mut tok, &self.stream)?;
            self.stream.synchronize()?;
            DraftCandidate {
                token_id: tok[0],
                q_dist: Vec::new(),
            }
        } else {
            let cand_n = DFLY_TOPN_CANDS.min(vocab);
            let key = 150usize;
            if self.use_cuda_graphs && self.dfly_topn_graphs.contains_key(&key) {
                self.dfly_topn_graphs[&key].launch(&self.stream)?;
            } else if self.use_cuda_graphs {
                self.stream.begin_capture()?;
                self.launch_dfly_hcorr_post_topn(cand_n, hi)?;
                let g = self.stream.end_capture_instantiate()?;
                g.launch(&self.stream)?;
                self.dfly_topn_graphs.insert(key, g);
            } else {
                self.launch_dfly_hcorr_post_topn(cand_n, hi)?;
            }
            {
                let dfly = self
                    .dfly
                    .as_ref()
                    .ok_or_else(|| "missing dfly state".to_string())?;
                // SAFETY: dfly.h_cand holds DFLY_KMAX * DFLY_TOPN_CANDS >= cand_n i32s.
                let c_ids = unsafe {
                    core::slice::from_raw_parts_mut(dfly.h_cand.as_ptr() as *mut i32, cand_n)
                };
                dfly.d_cand.download_at_async(0, c_ids, &self.stream)?;
                // SAFETY: dfly.h_cscore holds max_batch_reqs * DFLY_TOPN_CANDS >= cand_n f32s.
                let c_sc = unsafe {
                    core::slice::from_raw_parts_mut(dfly.h_cscore.as_ptr() as *mut f32, cand_n)
                };
                dfly.d_cscore.download_at_async(0, c_sc, &self.stream)?;
                self.stream.synchronize()?;
                self.dfly_cand_ids[..cand_n].copy_from_slice(c_ids);
                self.dfly_cand_scores[..cand_n].copy_from_slice(c_sc);
            }
            self.sample_dfly_cands(cand_n, false, sampling, rng_state)
        };
        Ok((cand, lm_reads))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dfly_phase1_j1(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        k_req: usize,
        hi: bool,
        fp16_i: i32,
        kv_q8_i: i32,
        sb: usize,
        theta_sparse: f32,
    ) -> Result<(f32, usize), String> {
        let b = k_req + 1;
        let max_blocks = self.kv_pool.max_dsa_blocks.max(1);
        let use_sparse = {
            let mut body_toks = [DFLY_MASK_ID; DFLY_BMAX];
            body_toks[0] = anchor_tok;
            let _ = self.stage_embed_tokens(&body_toks[..b], 0)?;
            // SAFETY: h_pos holds at least b <= DFLY_BMAX i32 elements.
            let pos_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_pos.as_mut_ptr() as *mut i32, b)
            };
            pos_s[0] = anchor_pos as i32;
            for j in 1..b {
                pos_s[j] = (anchor_pos + j) as i32;
            }
            self.d_pos.upload_async(pos_s, &self.stream)?;
            // SAFETY: h_swa_rings holds at least max_chunk >= 1 i32 element.
            let sr_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_swa_rings.as_mut_ptr() as *mut i32, 1)
            };
            sr_s[0] = seq.swa_ring_id as i32;
            self.d_swa_rings.upload_async(sr_s, &self.stream)?;
            let _ = self.upload_block_tables_dirty(&[seq.block_table.as_slice()], max_blocks)?;
            self.stage_dfly_active_top_g(&[seq.swa_ring_id])?
        };

        let graph_key = if use_sparse { 1000usize + k_req } else { k_req };
        let has_dfly_graph = self.use_cuda_graphs && self.dfly_graphs.contains_key(&graph_key);
        let mut cap_graph_set: Option<DflyGraphSet> = None;
        {
            if has_dfly_graph {
                self.dfly_graphs[&graph_key].body_j1.launch(&self.stream)?;
            } else if self.use_cuda_graphs {
                self.stream.begin_capture()?;
                self.launch_dfly_body_j1(b, sb, hi, fp16_i, kv_q8_i, theta_sparse, use_sparse)?;
                let body_j1 = self.stream.end_capture_instantiate()?;
                body_j1.launch(&self.stream)?;
                let mut hc_steps = Vec::with_capacity(k_req);
                for _ in 0..k_req {
                    hc_steps.push(None);
                }
                cap_graph_set = Some(DflyGraphSet { body_j1, hc_steps });
            } else {
                self.launch_dfly_body_j1(b, sb, hi, fp16_i, kv_q8_i, theta_sparse, use_sparse)?;
            }
        }
        if let Some(gs) = cap_graph_set {
            self.dfly_graphs.insert(graph_key, gs);
        }

        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        // SAFETY: dfly.h_conf holds 1 f32 in pinned host memory exclusively used by this D2H copy.
        let conf_s =
            unsafe { core::slice::from_raw_parts_mut(dfly.h_conf.as_ptr() as *mut f32, 1) };
        dfly.d_conf.download_at_async(0, conf_s, &self.stream)?;
        self.stream.synchronize()?;
        Ok((conf_s[0], graph_key))
    }

    #[allow(clippy::too_many_arguments)]
    fn dfly_draft_tokens_inner(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        k_req: usize,
        min_conf_j1: f32,
        sampling: &SamplingParams,
        rng_state: &mut u64,
        apply_post_k: bool,
    ) -> Result<Vec<DraftCandidate>, String> {
        let k_req = k_req.min(self.dfly_max_k).min(DFLY_KMAX);
        if self.dfly.is_none()
            || k_req == 0
            || self.layers.len() <= DFLY_TARGET_KV_LAYERS[DFLY_NUM_LAYERS - 1]
        {
            return Ok(Vec::new());
        }
        {
            let Some(ref dfly) = self.dfly else {
                return Ok(Vec::new());
            };
            if seq.swa_ring_id >= dfly.has_hidden.len() || !dfly.has_hidden[seq.swa_ring_id] {
                return Ok(Vec::new());
            }
        }

        let t_dfly = Instant::now();
        let cfg = self.cfg().clone();
        let hi = false;
        let fp16_i = if self.prec.fp16_act { 1i32 } else { 0i32 };
        let kv_q8_i = if self.prec.kv_q8 || self.kv_pool.dtype.is_q8() {
            1i32
        } else {
            0i32
        };
        let sb = self.kv_pool.dtype.slot_bytes();
        let theta_sparse = cfg.theta_sparse as f32;

        let (conf_1, body_graph_key) = self.run_dfly_phase1_j1(
            anchor_tok,
            anchor_pos,
            seq,
            k_req,
            hi,
            fp16_i,
            kv_q8_i,
            sb,
            theta_sparse,
        )?;

        let (abort_all, eff_k) = if let Some(ref mut ctrl) = self.dfly_ctrl {
            let dec = ctrl.decide_after_j1(conf_1, k_req);
            (dec.abort_all, dec.lm_head_rows.clamp(1, k_req))
        } else {
            let ab = !dfly_should_accept_conf(conf_1, min_conf_j1);
            (ab, k_req)
        };
        if abort_all {
            let elapsed_us = t_dfly.elapsed().as_micros() as u64;
            self.dfly_last_n_confs = 0;
            self.dfly_last_draft_ms = (elapsed_us as f32) * 1e-3;
            self.telemetry.dfly2_us = self.telemetry.dfly2_us.saturating_add(elapsed_us);
            self.telemetry.vram_bytes_moved = self
                .telemetry
                .vram_bytes_moved
                .saturating_add(self.dfly_weight_bytes);
            return Ok(Vec::new());
        }

        let lm_code_opt = if self.head.lm_head.format == WeightFormat::F32 {
            Some(0i32)
        } else {
            weight_fmt_to_sk(self.head.lm_head.format)
                .ok()
                .map(|c| c as i32)
        };
        let cand_n = DFLY_TOPN_CANDS.min(cfg.vocab);
        let greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        let mut lm_head_reads = 0u64;
        let mut drafted = Vec::with_capacity(eff_k);
        let mut confs = [0.0f32; DFLY_KMAX];
        confs[0] = conf_1;
        let mut n_confs = 1usize;

        if eff_k == 1 || lm_code_opt.is_none() || cand_n == 0 {
            let (cand1, r1) = self.sample_dfly_from_hcorr(sampling, rng_state, hi)?;
            lm_head_reads = lm_head_reads.saturating_add(r1);
            let mut prev_tok = cand1.token_id;
            drafted.push(cand1);
            for j in 2..=eff_k {
                let _ = self.stage_embed_tokens(&[prev_tok], DFLY_BMAX + j - 1)?;
                self.launch_dfly_hc_conf_only(j, hi, fp16_i)?;
                let conf_val = {
                    let dfly = self
                        .dfly
                        .as_ref()
                        .ok_or_else(|| "missing dfly state".to_string())?;
                    // SAFETY: dfly.h_conf holds 1 f32 in pinned host memory.
                    let conf_s = unsafe {
                        core::slice::from_raw_parts_mut(dfly.h_conf.as_ptr() as *mut f32, 1)
                    };
                    dfly.d_conf.download_at_async(0, conf_s, &self.stream)?;
                    self.stream.synchronize()?;
                    conf_s[0]
                };
                if !dfly_should_accept_conf(conf_val, self.dfly_conf_threshold) {
                    break;
                }
                let (cand_j, rj) = self.sample_dfly_from_hcorr(sampling, rng_state, hi)?;
                lm_head_reads = lm_head_reads.saturating_add(rj);
                prev_tok = cand_j.token_id;
                confs[n_confs] = conf_val;
                n_confs += 1;
                drafted.push(cand_j);
            }
        } else {
            let lm_code_i = lm_code_opt.unwrap_or(0);
            let uva_embed_ptr = if self.embed_host_uva_ptr != 0 {
                self.embed_host_uva_ptr
            } else if self.embed_host_table.is_none() {
                self.head.embed_ptr
            } else {
                0u64
            };
            let can_gpu_loop = uva_embed_ptr != 0
                && cand_n <= DFLY_TOPN_CANDS
                && (DFLY_HIDDEN & 255) == 0
                && self.dfly.as_ref().is_some_and(|d| {
                    d.hc_gate.k == 2 * DFLY_HIDDEN
                        && (d.hc_gate.n & 63) == 0
                        && (d.hc_down.n & 15) == 0
                        && is_soa8_eligible(d.hc_gate.format, d.hc_gate.n, d.hc_gate.k)
                        && is_soa8_eligible(d.hc_up.format, d.hc_up.n, d.hc_up.k)
                        && is_soa8_eligible(d.hc_down.format, d.hc_down.n, d.hc_down.k)
                });
            if can_gpu_loop {
                let cont_thr = if apply_post_k && !self.vcache.deterministic {
                    (self.dfly_conf_threshold * DFLY_WAVE10_CONT_CONF_SCALE).min(0.20)
                } else {
                    self.dfly_conf_threshold
                };
                let mut u_draws = [-1.0f32; 8];
                if !greedy {
                    for slot in u_draws.iter_mut().take(eff_k) {
                        *slot = next_rng_u01_f32(rng_state);
                    }
                }
                let ctrl = DflyLoopCtrl {
                    u_draws,
                    inv_temp: if greedy {
                        0.0
                    } else {
                        1.0 / sampling.temperature.max(1e-5)
                    },
                    top_p: sampling.top_p,
                    top_k: sampling.top_k as i32,
                    cont_thr,
                };
                {
                    let dfly = self
                        .dfly
                        .as_ref()
                        .ok_or_else(|| "missing dfly state".to_string())?;
                    // SAFETY: h_loop_ctrl holds >= size_of::<DflyLoopCtrl>() pinned bytes.
                    let ctrl_bytes = unsafe {
                        core::slice::from_raw_parts(
                            &ctrl as *const DflyLoopCtrl as *const u8,
                            core::mem::size_of::<DflyLoopCtrl>(),
                        )
                    };
                    // SAFETY: h_loop_ctrl is exclusively accessed on this host thread before async H2D.
                    let dst_ctrl = unsafe {
                        core::slice::from_raw_parts_mut(
                            dfly.h_loop_ctrl.as_ptr() as *mut u8,
                            ctrl_bytes.len(),
                        )
                    };
                    dst_ctrl.copy_from_slice(ctrl_bytes);
                    dfly.d_loop_ctrl.upload_at_async(0, dst_ctrl, &self.stream)?;
                }
                let loop_key = 200usize + eff_k;
                if self.use_cuda_graphs && self.dfly_topn_graphs.contains_key(&loop_key) {
                    self.dfly_topn_graphs[&loop_key].launch(&self.stream)?;
                } else if self.use_cuda_graphs {
                    self.stream.begin_capture()?;
                    self.launch_dfly_full_loop_graph(
                        uva_embed_ptr,
                        eff_k,
                        cand_n,
                        lm_code_i,
                        hi,
                        fp16_i,
                    )?;
                    let g = self.stream.end_capture_instantiate()?;
                    g.launch(&self.stream)?;
                    self.dfly_topn_graphs.insert(loop_key, g);
                } else {
                    self.launch_dfly_full_loop_graph(
                        uva_embed_ptr,
                        eff_k,
                        cand_n,
                        lm_code_i,
                        hi,
                        fp16_i,
                    )?;
                }
                lm_head_reads = lm_head_reads.saturating_add(self.head.lm_head.bytes as u64);

                let dfly = self
                    .dfly
                    .as_ref()
                    .ok_or_else(|| "missing dfly state".to_string())?;
                let d2h_bytes = if greedy {
                    DFLY_LOOP_OUT_GREEDY_BYTES
                } else {
                    core::mem::size_of::<DflyLoopOut>()
                };
                // SAFETY: h_loop_out holds >= size_of::<DflyLoopOut>() pinned bytes.
                let out_dst = unsafe {
                    core::slice::from_raw_parts_mut(dfly.h_loop_out.as_ptr() as *mut u8, d2h_bytes)
                };
                dfly.d_loop_out.download_at_async(0, out_dst, &self.stream)?;
                self.stream.synchronize()?;
                // SAFETY: stream synchronized; h_loop_out is aligned and populated up to d2h_bytes.
                let loop_out = unsafe { &*(dfly.h_loop_out.as_ptr() as *const DflyLoopOut) };
                let draft_n = (loop_out.draft_n as usize).clamp(1, eff_k);
                for s in 0..draft_n {
                    if s > 0 {
                        confs[s] = loop_out.confs[s];
                    }
                    if greedy {
                        drafted.push(DraftCandidate {
                            token_id: loop_out.toks[s],
                            q_dist: Vec::new(),
                        });
                    } else {
                        let qc = (loop_out.q_counts[s] as usize).min(DFLY_TOPN_CANDS);
                        let mut q_dist = Vec::with_capacity(qc.max(1));
                        for i in 0..qc {
                            q_dist.push((loop_out.q_ids[s][i], loop_out.q_probs[s][i]));
                        }
                        if q_dist.is_empty() {
                            q_dist.push((loop_out.toks[s], 1.0));
                        }
                        drafted.push(DraftCandidate {
                            token_id: loop_out.toks[s],
                            q_dist,
                        });
                    }
                }
                n_confs = draft_n;
            } else {
                let has_topn_graph =
                    self.use_cuda_graphs && self.dfly_topn_graphs.contains_key(&eff_k);
                if has_topn_graph {
                    self.dfly_topn_graphs[&eff_k].launch(&self.stream)?;
                } else if self.use_cuda_graphs {
                    self.stream.begin_capture()?;
                    self.launch_dfly_topn_only(eff_k, cand_n, hi)?;
                    self.launch_dfly_cand_score_only(1, cand_n, lm_code_i, hi)?;
                    let tg = self.stream.end_capture_instantiate()?;
                    tg.launch(&self.stream)?;
                    self.dfly_topn_graphs.insert(eff_k, tg);
                } else {
                    self.launch_dfly_topn_only(eff_k, cand_n, hi)?;
                    self.launch_dfly_cand_score_only(1, cand_n, lm_code_i, hi)?;
                }
                lm_head_reads = lm_head_reads.saturating_add(self.head.lm_head.bytes as u64);

                {
                    let dfly = self
                        .dfly
                        .as_ref()
                        .ok_or_else(|| "missing dfly state".to_string())?;
                    // SAFETY: dfly.h_cand holds DFLY_KMAX * DFLY_TOPN_CANDS >= eff_k * cand_n i32 elements.
                    let c_ids_all = unsafe {
                        core::slice::from_raw_parts_mut(
                            dfly.h_cand.as_ptr() as *mut i32,
                            eff_k * cand_n,
                        )
                    };
                    dfly.d_cand.download_at_async(0, c_ids_all, &self.stream)?;
                    // SAFETY: dfly.h_cscore holds DFLY_TOPN_CANDS >= cand_n f32 elements.
                    let c_sc = unsafe {
                        core::slice::from_raw_parts_mut(dfly.h_cscore.as_ptr() as *mut f32, cand_n)
                    };
                    dfly.d_cscore.download_at_async(0, c_sc, &self.stream)?;
                    self.stream.synchronize()?;
                    // SAFETY: stream synchronized; dfly.h_cand holds eff_k * cand_n valid i32s.
                    let c_ids = unsafe {
                        core::slice::from_raw_parts(dfly.h_cand.as_ptr() as *const i32, cand_n)
                    };
                    self.dfly_cand_ids[..cand_n].copy_from_slice(c_ids);
                    self.dfly_cand_scores[..cand_n].copy_from_slice(c_sc);
                }
                let cand1 = self.sample_dfly_cands(cand_n, greedy, sampling, rng_state);
                let mut prev_tok = cand1.token_id;
                drafted.push(cand1);

                for j in 2..=eff_k {
                    let _ = self.stage_embed_tokens(&[prev_tok], DFLY_BMAX + j - 1)?;
                    let hc_graph_ready = self.use_cuda_graphs
                        && self
                            .dfly_graphs
                            .get(&body_graph_key)
                            .is_some_and(|gs| {
                                j - 1 < gs.hc_steps.len() && gs.hc_steps[j - 1].is_some()
                            });
                    if hc_graph_ready {
                        self.dfly_graphs[&body_graph_key].hc_steps[j - 1]
                            .as_ref()
                            .ok_or_else(|| format!("missing dfly hc graph k={k_req} j={j}"))?
                            .launch(&self.stream)?;
                    } else if self.use_cuda_graphs
                        && self
                            .dfly_graphs
                            .get(&body_graph_key)
                            .is_some_and(|gs| j - 1 < gs.hc_steps.len())
                    {
                        self.stream.begin_capture()?;
                        self.launch_dfly_hc_step(j, true, cand_n, lm_code_opt, hi, fp16_i)?;
                        let g = self.stream.end_capture_instantiate()?;
                        g.launch(&self.stream)?;
                        if let Some(gs) = self.dfly_graphs.get_mut(&body_graph_key) {
                            gs.hc_steps[j - 1] = Some(g);
                        }
                    } else {
                        self.launch_dfly_hc_step(j, true, cand_n, lm_code_opt, hi, fp16_i)?;
                    }

                    let (stop_low_conf, conf_val) = {
                        let dfly = self
                            .dfly
                            .as_ref()
                            .ok_or_else(|| "missing dfly state".to_string())?;
                        // SAFETY: dfly.h_conf holds 1 f32 in pinned host memory.
                        let conf_s = unsafe {
                            core::slice::from_raw_parts_mut(dfly.h_conf.as_ptr() as *mut f32, 1)
                        };
                        dfly.d_conf.download_at_async(0, conf_s, &self.stream)?;
                        // SAFETY: dfly.h_cscore holds DFLY_TOPN_CANDS >= cand_n f32 elements.
                        let c_sc = unsafe {
                            core::slice::from_raw_parts_mut(
                                dfly.h_cscore.as_ptr() as *mut f32,
                                cand_n,
                            )
                        };
                        dfly.d_cscore.download_at_async(0, c_sc, &self.stream)?;
                        self.stream.synchronize()?;
                        let cv = conf_s[0];
                        let cont_thr = if apply_post_k && !self.vcache.deterministic {
                            (self.dfly_conf_threshold * DFLY_WAVE10_CONT_CONF_SCALE).min(0.20)
                        } else {
                            self.dfly_conf_threshold
                        };
                        let stop = !dfly_should_accept_conf(cv, cont_thr);
                        if !stop {
                            // SAFETY: stream synchronized; dfly.h_cand holds eff_k * cand_n valid i32s.
                            let c_ids = unsafe {
                                core::slice::from_raw_parts(
                                    (dfly.h_cand.as_ptr() as *const i32).add((j - 1) * cand_n),
                                    cand_n,
                                )
                            };
                            self.dfly_cand_ids[..cand_n].copy_from_slice(c_ids);
                            self.dfly_cand_scores[..cand_n].copy_from_slice(c_sc);
                        }
                        (stop, cv)
                    };
                    if stop_low_conf {
                        break;
                    }
                    let cand_j = self.sample_dfly_cands(cand_n, greedy, sampling, rng_state);
                    prev_tok = cand_j.token_id;
                    confs[n_confs] = conf_val;
                    n_confs += 1;
                    drafted.push(cand_j);
                }
            }
        }

        if apply_post_k {
            if let Some(ref ctrl) = self.dfly_ctrl {
                let best_k = ctrl.select_post_draft_k(&confs[..drafted.len()]);
                drafted.truncate(best_k);
                n_confs = best_k;
            }
        }

        self.dfly_last_confs[..n_confs].copy_from_slice(&confs[..n_confs]);
        self.dfly_last_n_confs = n_confs;
        let elapsed_us = t_dfly.elapsed().as_micros() as u64;
        self.dfly_last_draft_ms = (elapsed_us as f32) * 1e-3;
        self.telemetry.dfly2_us = self.telemetry.dfly2_us.saturating_add(elapsed_us);
        self.telemetry.vram_bytes_moved = self
            .telemetry
            .vram_bytes_moved
            .saturating_add(self.dfly_weight_bytes)
            .saturating_add(lm_head_reads);
        Ok(drafted)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dfly_full_loop_graph(
        &self,
        uva_embed_ptr: u64,
        eff_k: usize,
        cand_n: usize,
        lm_code_i: i32,
        hi: bool,
        fp16_i: i32,
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cfg = self.cfg();
        let lm_is_soa8 = is_soa8_eligible(
            self.head.lm_head.format,
            self.head.lm_head.n,
            self.head.lm_head.k,
        );
        let ctrl_ptr = dfly.d_loop_ctrl.as_device_ptr();
        let out_ptr = dfly.d_loop_out.as_device_ptr();
        let hc_out_off = if dfly.hc_gate.n > 0 {
            (dfly.hc_gate.k + dfly.hc_gate.n - 1) / dfly.hc_gate.n
        } else {
            0
        };
        self.launch_dfly_topn_only(eff_k, cand_n, hi)?;
        self.launch_dfly_cand_score_only(1, cand_n, lm_code_i, hi)?;
        self.launch_dfly_pick_cand_step(
            dfly.d_cand.as_device_ptr(),
            dfly.d_cscore.as_device_ptr(),
            ctrl_ptr,
            out_ptr,
            cand_n,
            0,
        )?;
        for j in 2..=eff_k {
            let step_idx = j - 1;
            let prev_tok_ptr = out_ptr + (8 + (step_idx - 1) * 4) as u64;
            let cand_ptr = dfly.d_cand.as_device_ptr() + ((j - 1) * cand_n * 4) as u64;
            self.launch_dfly_hc_prep_q8_guarded(
                uva_embed_ptr,
                prev_tok_ptr,
                dfly.d_hf.as_device_ptr(),
                1,
                j,
                dfly.hc_hidden_norm_ptr,
                dfly.hc_embed_norm_ptr,
                0u64,
                out_ptr,
                DFLY_HIDDEN,
                1,
                cfg.rms_eps,
                fp16_i,
                hi,
            )?;
            self.launch_dfly_hc_mlp_m1_guarded(
                dfly.hc_gate.dev_ptr,
                dfly.hc_up.dev_ptr,
                dfly.hc_down.dev_ptr,
                dfly.hc_gate.format,
                dfly.hc_up.format,
                dfly.hc_down.format,
                dfly.hc_gate.n,
                dfly.hc_gate.k,
                dfly.hc_down.n,
                dfly.hc_down.k,
                hc_out_off,
                self.d_o_proj.as_device_ptr(),
                out_ptr,
                hi,
            )?;
            self.launch_dfly_hcorr_conf_guarded(
                dfly.d_hf.as_device_ptr(),
                j,
                self.d_o_proj.as_device_ptr(),
                dfly.conf_w_ptr,
                dfly.conf_b_ptr,
                dfly.d_hcorr.as_device_ptr(),
                ctrl_ptr,
                out_ptr,
                DFLY_HIDDEN,
                step_idx,
                true,
            )?;
            self.launch_dfly_cand_score_dp4a_guarded(
                self.head.lm_head.dev_ptr,
                cand_ptr,
                dfly.d_hcorr.as_device_ptr(),
                dfly.d_cscore.as_device_ptr(),
                out_ptr,
                cand_n,
                DFLY_HIDDEN,
                lm_code_i,
                lm_is_soa8,
                hi,
            )?;
            self.launch_dfly_pick_cand_step(
                cand_ptr,
                dfly.d_cscore.as_device_ptr(),
                ctrl_ptr,
                out_ptr,
                cand_n,
                step_idx,
            )?;
        }
        Ok(())
    }

    fn launch_dfly_batch_k1_post_greedy(&self, n_pass: usize, hi: bool) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        self.launch_dfly_compact_hcorr_rows(
            dfly.d_hcorr.as_device_ptr(),
            self.d_cur.as_device_ptr(),
            self.d_phys_dsa.as_device_ptr(),
            n_pass,
            DFLY_HIDDEN,
        )?;
        self.trunk_linear_t(
            &self.head.lm_head,
            self.d_cur.as_device_ptr(),
            self.logits_ptr(),
            n_pass,
            hi,
        )?;
        self.launch_argmax_gpu_only(n_pass)
    }

    fn launch_dfly_batch_k1_post_topn(
        &self,
        n_pass: usize,
        cand_n: usize,
        hi: bool,
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let vocab = self.weights.manifest.config.vocab;
        self.launch_dfly_compact_hcorr_rows(
            dfly.d_hcorr.as_device_ptr(),
            self.d_cur.as_device_ptr(),
            self.d_phys_dsa.as_device_ptr(),
            n_pass,
            DFLY_HIDDEN,
        )?;
        self.trunk_linear_t(
            &self.head.lm_head,
            self.d_cur.as_device_ptr(),
            self.logits_ptr(),
            n_pass,
            hi,
        )?;
        self.launch_dfly_topn_from_logits(n_pass, cand_n)?;
        self.launch_dfly_gather_topn_scores(
            self.logits_ptr(),
            dfly.d_cand.as_device_ptr(),
            dfly.d_cscore.as_device_ptr(),
            vocab,
            n_pass,
            cand_n,
        )
    }

    fn sample_dfly_cands(
        &self,
        cand_n: usize,
        greedy: bool,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> DraftCandidate {
        if greedy {
            let mut best_i = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for ci in 0..cand_n {
                if self.dfly_cand_scores[ci] > best_s {
                    best_s = self.dfly_cand_scores[ci];
                    best_i = ci;
                }
            }
            DraftCandidate {
                token_id: self.dfly_cand_ids[best_i],
                q_dist: Vec::new(),
            }
        } else {
            let probs = compute_target_probs(&self.dfly_cand_scores[..cand_n], sampling);
            let q_dist: Vec<(i32, f32)> = probs
                .iter()
                .map(|&(ci, p)| (self.dfly_cand_ids[ci], p as f32))
                .collect();
            let tok = sample_q_dist(&q_dist, rng_state);
            DraftCandidate {
                token_id: tok,
                q_dist,
            }
        }
    }

    fn dfly_draft_one_k1(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        min_conf: f32,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Option<(DraftCandidate, f32)>, String> {
        if self.dfly.is_none()
            || self.layers.len() <= DFLY_TARGET_KV_LAYERS[DFLY_NUM_LAYERS - 1]
        {
            return Ok(None);
        }
        {
            let Some(ref dfly) = self.dfly else {
                return Ok(None);
            };
            if seq.swa_ring_id >= dfly.has_hidden.len() || !dfly.has_hidden[seq.swa_ring_id] {
                return Ok(None);
            }
        }
        let t_dfly = Instant::now();
        let hi = false;
        let fp16_i = if self.prec.fp16_act { 1i32 } else { 0i32 };
        let kv_q8_i = if self.prec.kv_q8 || self.kv_pool.dtype.is_q8() {
            1i32
        } else {
            0i32
        };
        let sb = self.kv_pool.dtype.slot_bytes();
        let theta_sparse = self.cfg().theta_sparse as f32;
        let (conf_1, _) = self.run_dfly_phase1_j1(
            anchor_tok,
            anchor_pos,
            seq,
            1,
            hi,
            fp16_i,
            kv_q8_i,
            sb,
            theta_sparse,
        )?;
        if !dfly_should_accept_conf(conf_1, min_conf) {
            self.telemetry.dfly2_us = self
                .telemetry
                .dfly2_us
                .saturating_add(t_dfly.elapsed().as_micros() as u64);
            self.telemetry.vram_bytes_moved = self
                .telemetry
                .vram_bytes_moved
                .saturating_add(self.dfly_weight_bytes);
            return Ok(None);
        }
        let (cand, lm_reads) = self.sample_dfly_from_hcorr(sampling, rng_state, hi)?;
        self.telemetry.dfly2_us = self
            .telemetry
            .dfly2_us
            .saturating_add(t_dfly.elapsed().as_micros() as u64);
        self.telemetry.vram_bytes_moved = self
            .telemetry
            .vram_bytes_moved
            .saturating_add(self.dfly_weight_bytes)
            .saturating_add(lm_reads);
        Ok(Some((cand, conf_1)))
    }

    pub fn dfly_draft_tokens(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        max_draft: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        self.last_spec_was_batched = false;
        self.dfly_last_used_suffix = false;
        let k_req = max_draft.min(self.dfly_max_k).min(DFLY_KMAX);
        self.dfly_draft_tokens_inner(
            anchor_tok,
            anchor_pos,
            seq,
            k_req,
            self.dfly_conf_threshold,
            sampling,
            rng_state,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dfly_draft_tokens_with_history(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        history: &[i32],
        max_draft: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        self.last_spec_was_batched = false;
        if self.dfly.is_none() || max_draft == 0 {
            return Ok(Vec::new());
        }
        let action = if let Some(ref mut ctrl) = self.dfly_ctrl {
            ctrl.plan_pre_draft(seq.swa_ring_id, history, anchor_tok, max_draft)
        } else {
            DflyPreDraftAction::RunDfly {
                k_req: max_draft.min(self.dfly_max_k).min(DFLY_KMAX),
                min_conf_j1: self.dfly_conf_threshold,
            }
        };
        match action {
            DflyPreDraftAction::Skip => {
                self.dfly_last_used_suffix = false;
                self.dfly_last_n_confs = 0;
                self.dfly_last_draft_ms = 0.0;
                Ok(Vec::new())
            }
            DflyPreDraftAction::SuffixDraft(sm) => {
                self.dfly_last_used_suffix = true;
                self.dfly_last_n_confs = 0;
                self.dfly_last_draft_ms = 0.0;
                Ok(sm.to_draft_candidates())
            }
            DflyPreDraftAction::RunDfly { k_req, min_conf_j1 } => {
                self.dfly_last_used_suffix = false;
                self.dfly_draft_tokens_inner(
                    anchor_tok,
                    anchor_pos,
                    seq,
                    k_req,
                    min_conf_j1,
                    sampling,
                    rng_state,
                    true,
                )
            }
        }
    }

    pub fn dfly_draft_batch_k1(
        &mut self,
        reqs: &[BatchedSpecDraftReq<'_>],
        max_drafted_slots: usize,
    ) -> Result<Vec<(Option<DraftCandidate>, u64)>, String> {
        let multi = self.dfly_draft_batch_multi_k(reqs, max_drafted_slots)?;
        Ok(multi
            .into_iter()
            .map(|(mut v, rng)| (if v.is_empty() { None } else { Some(v.remove(0)) }, rng))
            .collect())
    }

    pub fn dfly_draft_batch_multi_k(
        &mut self,
        reqs: &[BatchedSpecDraftReq<'_>],
        max_drafted_slots: usize,
    ) -> Result<Vec<(Vec<DraftCandidate>, u64)>, String> {
        let mut out: Vec<(Vec<DraftCandidate>, u64)> =
            reqs.iter().map(|r| (Vec::new(), r.rng_state)).collect();
        let c = reqs.len();
        if self.dfly.is_none()
            || self.vcache.deterministic
            || max_drafted_slots == 0
            || !(2..=4).contains(&c)
        {
            return Ok(out);
        }
        if self
            .dfly_ctrl
            .as_ref()
            .is_some_and(|ctrl| ctrl.needs_batched_baseline_probe(c))
        {
            self.last_spec_was_batched = false;
            return Ok(out);
        }
        let cap_slots = max_drafted_slots.min(self.batched_slot_meta.len());
        self.last_spec_was_batched = true;
        self.batched_spec_base_c = c;
        self.batched_spec_acc_mask = 0;
        self.batched_slot_meta = [(false, 0, 0.0); 4];
        self.batched_dfly_drafted_count = 0;
        self.batched_dfly_accepted_count = 0;
        self.dfly_last_draft_ms = 0.0;

        let (p_min_suf, min_conf_dfly, allow_roi_dfly) =
            if let Some(ref mut ctrl) = self.dfly_ctrl {
                let per_req_d = (ctrl.batched_cost_tracker().draft_ms_ema / (c as f32))
                    .clamp(0.25, 1.5);
                let p_suf = ctrl.batched_suffix_min_accept(c);
                let c_dfly = ctrl.min_batched_k1_conf(c, per_req_d);
                let allow = ctrl.allow_batched_dfly(c);
                (p_suf, c_dfly, allow)
            } else {
                (0.65, 0.78, true)
            };

        let mut slot_used_suf = [false; 4];
        let mut slot_conf = [0.0f32; 4];
        let mut drafted_slots = 0usize;

        for (i, r) in reqs.iter().enumerate() {
            let ring = r.seq.swa_ring_id;
            if let Some(suf) = self.batched_suffix.get_mut(ring) {
                suf.sync_with_anchor(r.history, r.anchor_tok);
                let rem = cap_slots.saturating_sub(drafted_slots);
                let want_k = r.max_k.min(2).min(rem);
                if r.eligible && want_k > 0 {
                    if let Some(sm) = suf.draft(want_k, DFLY_SUFFIX_MIN_MATCH_LEN) {
                        let p_est = suf.estimated_accept_prob(sm.match_len);
                        let take_k = if sm.len >= 2 && want_k >= 2 && p_est >= p_min_suf.max(0.72) {
                            2
                        } else if sm.len >= 1 && p_est >= p_min_suf {
                            1
                        } else {
                            0
                        };
                        if take_k > 0 {
                            for j in 0..take_k {
                                let tok = sm.tokens[j];
                                out[i].0.push(DraftCandidate {
                                    token_id: tok,
                                    q_dist: vec![(tok, 1.0)],
                                });
                            }
                            slot_used_suf[i] = true;
                            slot_conf[i] = 1.0;
                            drafted_slots += take_k;
                        }
                    }
                }
            }
        }

        let mut n_dfly_drafted = 0usize;
        if !allow_roi_dfly {
            self.dfly_last_draft_ms = 0.0;
        } else if self.batched_dfly_cooldown > 0 {
            self.batched_dfly_cooldown -= 1;
        } else {
            let rem_cap = cap_slots.saturating_sub(drafted_slots).min(4);
            let mut probe_idx = [0usize; 4];
            let mut n_req = 0usize;
            if rem_cap > 0
                && self.layers.len() > DFLY_TARGET_KV_LAYERS[DFLY_NUM_LAYERS - 1]
            {
                if let Some(ref dfly) = self.dfly {
                    for (i, r) in reqs.iter().enumerate() {
                        if n_req >= rem_cap {
                            break;
                        }
                        if !r.eligible || !out[i].0.is_empty() {
                            continue;
                        }
                        let ring = r.seq.swa_ring_id;
                        if ring < dfly.has_hidden.len() && dfly.has_hidden[ring] {
                            probe_idx[n_req] = i;
                            n_req += 1;
                        }
                    }
                }
            }
            let n_dfly_probed = n_req;
            let fp16_i = if self.prec.fp16_act { 1i32 } else { 0i32 };
            let kv_q8_i = if self.prec.kv_q8 || self.kv_pool.dtype.is_q8() {
                1i32
            } else {
                0i32
            };
            let can_batched_gpu = n_req > 0
                && DFLY_NH >= 16
                && (DFLY_NH & 15) == 0
                && (kv_q8_i != 0 || fp16_i != 0)
                && (DFLY_HIDDEN & 255) == 0
                && self
                    .dfly
                    .as_ref()
                    .is_some_and(|d| d.hc_gate.k == 2 * DFLY_HIDDEN && d.mtp_eh_proj.k == 2 * DFLY_HIDDEN);

            if can_batched_gpu {
                let t_dfly = Instant::now();
                let hi = false;
                let sb = self.kv_pool.dtype.slot_bytes();
                let theta_sparse = self.cfg().theta_sparse as f32;
                let max_blocks = self.kv_pool.max_dsa_blocks.max(1);
                let b = n_req * 2;
                let vocab = self.weights.manifest.config.vocab;
                let host_staged = self.embed_host_table.is_some();

                let use_sparse_batch = {
                    let mut body_toks = [DFLY_MASK_ID; DFLY_BMAX];
                    for ri in 0..n_req {
                        body_toks[2 * ri] = reqs[probe_idx[ri]].anchor_tok;
                        body_toks[2 * ri + 1] = DFLY_MASK_ID;
                    }
                    let _ = self.stage_embed_tokens(&body_toks[..b], 0)?;
                    // SAFETY: h_pos holds at least b <= DFLY_BMAX i32 elements.
                    let pos_s = unsafe {
                        core::slice::from_raw_parts_mut(self.h_pos.as_mut_ptr() as *mut i32, b)
                    };
                    // SAFETY: h_swa_rings holds at least n_req <= 4 i32 elements.
                    let sr_s = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_swa_rings.as_mut_ptr() as *mut i32,
                            n_req,
                        )
                    };
                    // SAFETY: h_seq_lens holds at least n_req <= 4 i32 elements.
                    let sl_s = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_seq_lens.as_mut_ptr() as *mut i32,
                            n_req,
                        )
                    };
                    // SAFETY: h_phys_dsa holds at least n_req <= 4 i32 elements.
                    let pd_s = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_phys_dsa.as_mut_ptr() as *mut i32,
                            n_req,
                        )
                    };
                    let mut bt_rows: [&[u32]; 4] = [&[]; 4];
                    let mut ring_arr = [0usize; 4];
                    for ri in 0..n_req {
                        let r = &reqs[probe_idx[ri]];
                        let ap = r.anchor_pos as i32;
                        pos_s[2 * ri] = ap;
                        pos_s[2 * ri + 1] = ap + 1;
                        sr_s[ri] = r.seq.swa_ring_id as i32;
                        sl_s[ri] = ap;
                        pd_s[ri] = if host_staged {
                            (2 * ri) as i32
                        } else {
                            r.anchor_tok
                        };
                        bt_rows[ri] = r.seq.block_table.as_slice();
                        ring_arr[ri] = r.seq.swa_ring_id;
                    }
                    self.d_pos.upload_async(pos_s, &self.stream)?;
                    self.d_swa_rings.upload_async(sr_s, &self.stream)?;
                    self.d_seq_lens.upload_async(sl_s, &self.stream)?;
                    self.d_phys_dsa.upload_async(pd_s, &self.stream)?;
                    let _ = self.upload_block_tables_dirty(&bt_rows[..n_req], max_blocks)?;
                    self.stage_dfly_active_top_g(&ring_arr[..n_req])?
                };

                let graph_key = if use_sparse_batch {
                    1100usize + n_req
                } else {
                    100usize + n_req
                };
                let has_batch_graph =
                    self.use_cuda_graphs && self.dfly_graphs.contains_key(&graph_key);
                let mut cap_batch_graph: Option<DflyGraphSet> = None;
                if has_batch_graph {
                    self.dfly_graphs[&graph_key].body_j1.launch(&self.stream)?;
                } else if self.use_cuda_graphs {
                    self.stream.begin_capture()?;
                    self.launch_dfly_batch_k1_body(
                        n_req,
                        max_blocks,
                        sb,
                        hi,
                        fp16_i,
                        kv_q8_i,
                        theta_sparse,
                        use_sparse_batch,
                    )?;
                    let body_j1 = self.stream.end_capture_instantiate()?;
                    body_j1.launch(&self.stream)?;
                    cap_batch_graph = Some(DflyGraphSet {
                        body_j1,
                        hc_steps: Vec::new(),
                    });
                } else {
                    self.launch_dfly_batch_k1_body(
                        n_req,
                        max_blocks,
                        sb,
                        hi,
                        fp16_i,
                        kv_q8_i,
                        theta_sparse,
                        use_sparse_batch,
                    )?;
                }
                if let Some(gs) = cap_batch_graph {
                    self.dfly_graphs.insert(graph_key, gs);
                }

                let mut conf_arr = [0.0f32; 4];
                {
                    let dfly = self
                        .dfly
                        .as_ref()
                        .ok_or_else(|| "missing dfly state".to_string())?;
                    // SAFETY: dfly.h_conf holds max_batch_reqs >= n_req f32s in pinned host memory.
                    let conf_s = unsafe {
                        core::slice::from_raw_parts_mut(dfly.h_conf.as_ptr() as *mut f32, n_req)
                    };
                    dfly.d_conf.download_at_async(0, conf_s, &self.stream)?;
                    self.stream.synchronize()?;
                    conf_arr[..n_req].copy_from_slice(conf_s);
                }

                let mut order: [usize; 4] = [0, 1, 2, 3];
                order[..n_req].sort_by(|&a, &b| {
                    conf_arr[b]
                        .total_cmp(&conf_arr[a])
                        .then_with(|| a.cmp(&b))
                });
                let mut pass_list: [(usize, usize, f32); 4] = [(0, 0, 0.0); 4];
                let mut n_pass = 0usize;
                for &ri in &order[..n_req] {
                    if drafted_slots + n_pass >= cap_slots {
                        break;
                    }
                    let cur_m = c + drafted_slots + n_pass;
                    let thr = if let Some(ref ctrl) = self.dfly_ctrl {
                        ctrl.min_batched_k1_marginal_conf(c, cur_m)
                    } else {
                        min_conf_dfly
                    };
                    if dfly_should_accept_conf(conf_arr[ri], thr) {
                        pass_list[n_pass] = (ri, probe_idx[ri], conf_arr[ri]);
                        n_pass += 1;
                    }
                }
                pass_list[..n_pass].sort_by_key(|&(ri, _, _)| ri);

                let mut lm_reads = 0u64;
                if n_pass > 0 {
                    {
                        // SAFETY: h_phys_dsa holds max_chunk >= n_pass i32 elements.
                        let pr_s = unsafe {
                            core::slice::from_raw_parts_mut(
                                self.h_phys_dsa.as_mut_ptr() as *mut i32,
                                n_pass,
                            )
                        };
                        for (p, &(ri, _, _)) in pass_list[..n_pass].iter().enumerate() {
                            pr_s[p] = ri as i32;
                        }
                        self.d_phys_dsa.upload_async(pr_s, &self.stream)?;
                    }
                    let all_greedy = pass_list[..n_pass].iter().all(|&(_, req_i, _)| {
                        let s = reqs[req_i].sampling;
                        s.temperature <= 0.0 || s.top_k == 1
                    });
                    lm_reads = self.head.lm_head.bytes as u64;
                    if all_greedy {
                        let post_key = 300usize + n_pass;
                        if self.use_cuda_graphs && self.dfly_topn_graphs.contains_key(&post_key) {
                            self.dfly_topn_graphs[&post_key].launch(&self.stream)?;
                        } else if self.use_cuda_graphs {
                            self.stream.begin_capture()?;
                            self.launch_dfly_batch_k1_post_greedy(n_pass, hi)?;
                            let g = self.stream.end_capture_instantiate()?;
                            g.launch(&self.stream)?;
                            self.dfly_topn_graphs.insert(post_key, g);
                        } else {
                            self.launch_dfly_batch_k1_post_greedy(n_pass, hi)?;
                        }
                        let mut toks = [0i32; 4];
                        self.d_argmax
                            .download_at_async(0, &mut toks[..n_pass], &self.stream)?;
                        self.stream.synchronize()?;
                        for (p, &(_, req_i, conf_1)) in pass_list[..n_pass].iter().enumerate() {
                            out[req_i].0.push(DraftCandidate {
                                token_id: toks[p],
                                q_dist: Vec::new(),
                            });
                            slot_used_suf[req_i] = false;
                            slot_conf[req_i] = conf_1;
                            n_dfly_drafted += 1;
                        }
                    } else {
                        let cand_n = DFLY_TOPN_CANDS.min(vocab);
                        let post_key = 400usize + n_pass;
                        if self.use_cuda_graphs && self.dfly_topn_graphs.contains_key(&post_key) {
                            self.dfly_topn_graphs[&post_key].launch(&self.stream)?;
                        } else if self.use_cuda_graphs {
                            self.stream.begin_capture()?;
                            self.launch_dfly_batch_k1_post_topn(n_pass, cand_n, hi)?;
                            let g = self.stream.end_capture_instantiate()?;
                            g.launch(&self.stream)?;
                            self.dfly_topn_graphs.insert(post_key, g);
                        } else {
                            self.launch_dfly_batch_k1_post_topn(n_pass, cand_n, hi)?;
                        }
                        {
                            let dfly = self
                                .dfly
                                .as_ref()
                                .ok_or_else(|| "missing dfly state".to_string())?;
                            // SAFETY: dfly.h_cand holds DFLY_KMAX * DFLY_TOPN_CANDS >= n_pass * cand_n i32s.
                            let c_ids_all = unsafe {
                                core::slice::from_raw_parts_mut(
                                    dfly.h_cand.as_ptr() as *mut i32,
                                    n_pass * cand_n,
                                )
                            };
                            dfly.d_cand.download_at_async(0, c_ids_all, &self.stream)?;
                            // SAFETY: dfly.h_cscore holds max_batch_reqs * DFLY_TOPN_CANDS >= n_pass * cand_n f32s.
                            let c_sc_all = unsafe {
                                core::slice::from_raw_parts_mut(
                                    dfly.h_cscore.as_ptr() as *mut f32,
                                    n_pass * cand_n,
                                )
                            };
                            dfly.d_cscore.download_at_async(0, c_sc_all, &self.stream)?;
                            self.stream.synchronize()?;
                        }
                        for (p, &(_, req_i, conf_1)) in pass_list[..n_pass].iter().enumerate() {
                            {
                                let dfly = self
                                    .dfly
                                    .as_ref()
                                    .ok_or_else(|| "missing dfly state".to_string())?;
                                // SAFETY: stream synchronized; dfly.h_cand and h_cscore hold n_pass * cand_n elements.
                                let c_ids = unsafe {
                                    core::slice::from_raw_parts(
                                        (dfly.h_cand.as_ptr() as *const i32).add(p * cand_n),
                                        cand_n,
                                    )
                                };
                                // SAFETY: stream synchronized; dfly.h_cscore holds n_pass * cand_n elements.
                                let c_sc = unsafe {
                                    core::slice::from_raw_parts(
                                        (dfly.h_cscore.as_ptr() as *const f32).add(p * cand_n),
                                        cand_n,
                                    )
                                };
                                self.dfly_cand_ids[..cand_n].copy_from_slice(c_ids);
                                self.dfly_cand_scores[..cand_n].copy_from_slice(c_sc);
                            }
                            let sampling = reqs[req_i].sampling;
                            let greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
                            let cand =
                                self.sample_dfly_cands(cand_n, greedy, sampling, &mut out[req_i].1);
                            out[req_i].0.push(cand);
                            slot_used_suf[req_i] = false;
                            slot_conf[req_i] = conf_1;
                            n_dfly_drafted += 1;
                        }
                    }
                }

                let elapsed_us = t_dfly.elapsed().as_micros() as u64;
                self.dfly_last_draft_ms = (elapsed_us as f32) * 1e-3;
                self.telemetry.dfly2_us = self.telemetry.dfly2_us.saturating_add(elapsed_us);
                self.telemetry.vram_bytes_moved = self
                    .telemetry
                    .vram_bytes_moved
                    .saturating_add(self.dfly_weight_bytes)
                    .saturating_add(lm_reads);
            } else if n_req > 0 {
                let t_dfly = Instant::now();
                for &i in &probe_idx[..n_req] {
                    let r = &reqs[i];
                    if drafted_slots >= cap_slots {
                        break;
                    }
                    if let Some((cand, conf_1)) = self.dfly_draft_one_k1(
                        r.anchor_tok,
                        r.anchor_pos,
                        r.seq,
                        min_conf_dfly,
                        r.sampling,
                        &mut out[i].1,
                    )? {
                        out[i].0.push(cand);
                        slot_used_suf[i] = false;
                        slot_conf[i] = conf_1;
                        drafted_slots += 1;
                        n_dfly_drafted += 1;
                    }
                }
                self.dfly_last_draft_ms = (t_dfly.elapsed().as_micros() as f32) * 1e-3;
            }
            if n_dfly_probed >= 2 && n_dfly_drafted == 0 {
                self.batched_dfly_zero_streak = self.batched_dfly_zero_streak.saturating_add(1);
                if self.batched_dfly_zero_streak >= 2 {
                    let sh = self.batched_dfly_zero_streak.saturating_sub(2).min(2);
                    self.batched_dfly_cooldown = (4u32 << sh).min(12);
                }
            }
        }
        self.batched_dfly_drafted_count = n_dfly_drafted;

        let mut row_cursor = 0usize;
        let mut b_idx = 0usize;
        for i in 0..c {
            if row_cursor < 32 {
                self.batched_spec_acc_mask |= 1u32 << (row_cursor as u32);
            }
            let k_i = out[i].0.len();
            for _ in 0..k_i {
                if b_idx < self.batched_slot_meta.len() {
                    self.batched_slot_meta[b_idx] =
                        (slot_used_suf[i], reqs[i].seq.swa_ring_id, slot_conf[i]);
                    b_idx += 1;
                }
            }
            row_cursor += 1 + k_i;
        }
        Ok(out)
    }
}

fn next_rng_u01_f32(rng_state: &mut u64) -> f32 {
    let mut x = *rng_state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    let u = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64);
    (u as f32).clamp(0.0, 0.999_999_94)
}

fn sample_q_dist(q_dist: &[(i32, f32)], rng_state: &mut u64) -> i32 {
    if q_dist.is_empty() {
        return 0;
    }
    let mut x = *rng_state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    let u = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64);
    let mut acc = 0.0f64;
    for &(tok, p) in q_dist {
        acc += p as f64;
        if acc >= u {
            return tok;
        }
    }
    q_dist[q_dist.len() - 1].0
}
