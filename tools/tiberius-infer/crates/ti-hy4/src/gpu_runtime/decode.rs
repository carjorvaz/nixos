use std::ffi::c_void;
use std::time::Instant;

use ti_cpu::{HY4_D, HY4_E, HY4_TOPK};
use ti_engram::{engram_hash, ENGRAM_COLS, ENGRAM_ROW_BYTES};
use ti_format::WeightFormat;
use ti_kv::{SeqKvState, KV_BLOCK_SIZE};
use ti_sched::{compute_target_probs, DraftCandidate, SamplingParams};

use crate::dfly2::{
    dfly_should_accept_conf, DFLY_BMAX, DFLY_HIDDEN, DFLY_KMAX, DFLY_MASK_ID, DFLY_MLP_INTER,
    DFLY_NH, DFLY_NUM_LAYERS, DFLY_Q_LORA, DFLY_TARGET_KV_LAYERS, DFLY_TOPN_CANDS,
};
use crate::profile::StepProfile;
use crate::weights::weight_fmt_to_sk;

use super::telemetry::{classify_step_tokens, Hy4PhaseTelemetry};
use super::{
    choose_hy4_prefill_pcie_take, BatchTokenStep, DecodeGraphSet, DflyGraphSet, Hy4GpuRuntime,
    ATTN_SUBCHUNK, MAX_GPU_MOE_TASKS, MAX_LOGIT_ROWS, PREFILL_D2D_MAX_SWAPS_PER_LAYER,
};

impl Hy4GpuRuntime {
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
        for i in 0..m {
            let pos = step.positions[i] as usize;
            engram_hash(
                ecfg,
                mo,
                step.tok_histories[i],
                pos,
                pos + 1,
                &mut self.scratch_row_ids,
                &mut val_dst[i * ENGRAM_COLS..(i + 1) * ENGRAM_COLS],
            );
            eng.reader.fetch_raw(
                &self.scratch_row_ids,
                &mut raw_dst[i * ENGRAM_COLS * ENGRAM_ROW_BYTES
                    ..(i + 1) * ENGRAM_COLS * ENGRAM_ROW_BYTES],
            )?;
        }
        Ok(true)
    }

    pub fn step_batch(&mut self, step: &BatchTokenStep<'_>) -> Result<Vec<f32>, String> {
        let m = step.tokens.len();
        if m == 0 {
            return Ok(Vec::new());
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
        let mut step_telem = Hy4PhaseTelemetry::default();
        if self.vcache.n_slots > 0 {
            self.poll_vcache_completions()?;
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

        let contig_prefill = if m >= 16 && self.cublas.is_some() {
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
        if contig_prefill.is_none() {
            assert!(
                m <= ATTN_SUBCHUNK,
                "non-contiguous batch size {m} > ATTN_SUBCHUNK ({ATTN_SUBCHUNK})"
            );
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
            // SAFETY: pinned staging buffer h_block_tables holds at least bt_rows * max_blocks i32 elements.
            let bt_s = unsafe {
                core::slice::from_raw_parts_mut(
                    self.h_block_tables.as_mut_ptr() as *mut i32,
                    bt_rows * max_blocks,
                )
            };
            for i in 0..m {
                pos_s[i] = step.positions[i];
                pd_s[i] = step.phys_slots[i].0 as i32;
                ps_s[i] = step.phys_slots[i].1 as i32;
                sr_s[i] = step.seq_states[i].swa_ring_id as i32;
                sl_s[i] = step.positions[i] + 1;
            }
            for i in 0..bt_rows {
                let bt = &step.seq_states[i].block_table;
                for (bi, &bid) in bt.iter().enumerate() {
                    if bi < max_blocks {
                        bt_s[i * max_blocks + bi] = bid as i32;
                    }
                }
            }
            self.d_pos.upload_async(pos_s, &self.stream)?;
            self.d_phys_dsa.upload_async(pd_s, &self.stream)?;
            self.d_phys_swa.upload_async(ps_s, &self.stream)?;
            self.d_swa_rings.upload_async(sr_s, &self.stream)?;
            self.d_seq_lens.upload_async(sl_s, &self.stream)?;
            self.d_block_tables.upload_async(bt_s, &self.stream)?;
            step_telem.pcie_dma_us = step_telem
                .pcie_dma_us
                .saturating_add(t_h2d_in.elapsed().as_micros() as u64);
            step_telem.pcie_bytes_moved = step_telem
                .pcie_bytes_moved
                .saturating_add(((m * 5 + bt_rows * max_blocks) * 4 + embed_bytes) as u64);
        }

        let t_emb = Instant::now();
        let is_graph_size = self.use_cuda_graphs && (1..=8).contains(&m);
        let mut capture_set: Option<DecodeGraphSet> =
            if is_graph_size && !self.decode_graphs.contains_key(&m) {
                Some(DecodeGraphSet {
                    embed: {
                        self.stream.begin_capture()?;
                        self.launch_embed(m)?;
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

        if let Some(ref gs) = self.decode_graphs.get(&m).filter(|_| is_graph_size) {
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

        let has_graph_ready = is_graph_size && self.decode_graphs.contains_key(&m);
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
                        let g = self.decode_graphs[&m].engram[il]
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
                self.decode_graphs[&m].part_a[il].launch(&self.stream)?;
            } else if let Some(ref mut cs) = capture_set {
                self.stream.begin_capture()?;
                self.launch_layer_part_a(
                    il,
                    m,
                    max_blocks,
                    hi,
                    fp16_i,
                    kv_q8_i,
                    contig_prefill,
                )?;
                let g = self.stream.end_capture_instantiate()?;
                g.launch(&self.stream)?;
                cs.part_a.push(g);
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
                    let sub_cp = contig_prefill.map(|(p0, ring)| (p0 + sub0 as i32, ring));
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
                self.decode_graphs[&m].part_b[il]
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
                    if self.vcache.n_slots > 0 && e < HY4_E {
                        if is_prefill {
                            pf_vcache_cnt[e] = pf_vcache_cnt[e].saturating_add(1);
                        } else {
                            let res_slot = self.vram_experts[base_ml + e]
                                .and_then(|ge| (ge.vcache_slot >= 0).then_some(ge.vcache_slot as usize));
                            self.vcache.touch_decode_hit(ml, e, ew, res_slot);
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
                        if !is_prefill && self.vcache.n_slots > 0 && e < HY4_E {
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
                        let min_pcie_cnt = if m >= ATTN_SUBCHUNK { 8usize } else { 16usize };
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
            let cpu_gen = if has_cpu {
                // SAFETY: ev_d2h_done synchronized; h_ew holds n_pairs valid f32s.
                let ew_host = unsafe {
                    core::slice::from_raw_parts(self.h_ew.as_ptr() as *const f32, n_pairs)
                };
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
                        core::slice::from_raw_parts(self.h_z_in.as_ptr() as *const u16, m * HY4_D)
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
                        core::slice::from_raw_parts(self.h_z_in.as_ptr() as *const f32, m * HY4_D)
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
            } else {
                None
            };

            let pcie_prequeued = if is_prefill && !self.scratch_pcie_eids.is_empty() {
                let t_pcie_pre = Instant::now();
                let first_eid = self.scratch_pcie_eids[0];
                let b0 = self.enqueue_pcie_upload(0, ml, first_eid)?;
                step_telem.pcie_bytes_moved = step_telem.pcie_bytes_moved.saturating_add(b0);
                if self.scratch_pcie_eids.len() > 1 {
                    let second_eid = self.scratch_pcie_eids[1];
                    let b1 = self.enqueue_pcie_upload(1, ml, second_eid)?;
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
                    && total_gpu_pairs <= ATTN_SUBCHUNK;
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
                        let b0 = self.enqueue_pcie_upload(0, ml, first_eid)?;
                        step_telem.pcie_bytes_moved =
                            step_telem.pcie_bytes_moved.saturating_add(b0);
                        if n_pcie > 1 {
                            let second_eid = self.scratch_pcie_eids[1];
                            let b1 = self.enqueue_pcie_upload(1, ml, second_eid)?;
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
                            let scratch_ptr = self.d_pcie_scratch[buf].as_device_ptr();
                            step_telem.vram_bytes_moved = step_telem
                                .vram_bytes_moved
                                .saturating_add(body_bytes as u64);
                            self.launch_one_gpu_expert(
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
                            let next_bytes = self.enqueue_pcie_upload(buf, ml, next_eid)?;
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
                    let first_bytes = self.enqueue_pcie_upload(0, ml, first_eid)?;
                    step_telem.pcie_bytes_moved =
                        step_telem.pcie_bytes_moved.saturating_add(first_bytes);
                    if n_pcie > 1 {
                        let second_eid = self.scratch_pcie_eids[1];
                        let second_bytes = self.enqueue_pcie_upload(1, ml, second_eid)?;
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
                            && total_res_pairs <= ATTN_SUBCHUNK
                            && self.scratch_m1_eids.len() + self.scratch_m2_eids.len()
                                <= MAX_GPU_MOE_TASKS
                        {
                            self.launch_decode_gpu_experts_batched(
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
                            let scratch_ptr = self.d_pcie_scratch[buf].as_device_ptr();
                            let y_out = y_base + (p_off * HY4_D * 4) as u64;
                            step_telem.vram_bytes_moved = step_telem
                                .vram_bytes_moved
                                .saturating_add(body_bytes as u64);
                            if mg == 1 {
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
                            }
                            if self.vcache.n_slots > 0 && d2d_swaps < self.vcache_max_swaps {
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
                            let next_bytes = self.enqueue_pcie_upload(buf, ml, next_eid)?;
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
            let rem_swaps = self.vcache_max_swaps.saturating_sub(d2d_swaps);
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
            if has_cpu {
                // SAFETY: wait_layer finished writing h_z_cpu with m * HY4_D f32s.
                let zcpu_host = unsafe {
                    core::slice::from_raw_parts(self.h_z_cpu.as_ptr() as *const f32, m * HY4_D)
                };
                self.d_z_cpu.upload_async(zcpu_host, &self.stream_d2h)?;
                self.ev_zcpu_ready.record(&self.stream_d2h)?;
                self.stream.wait_event(&self.ev_zcpu_ready)?;
                step_telem.pcie_bytes_moved = step_telem
                    .pcie_bytes_moved
                    .saturating_add((m * HY4_D * 4) as u64);
            }
            if total_gpu_pairs == 0 {
                if has_cpu {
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
                }
            } else if is_prefill {
                if has_cpu {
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

            if has_graph_ready {
                self.decode_graphs[&m].part_c[il]
                    .as_ref()
                    .ok_or_else(|| format!("missing part_c graph m={m} layer={il}"))?
                    .launch(&self.stream)?;
            } else if let Some(ref mut cs) = capture_set {
                self.stream.begin_capture()?;
                self.launch_layer_part_c(il, m, hi)?;
                let g = self.stream.end_capture_instantiate()?;
                g.launch(&self.stream)?;
                cs.part_c.push(Some(g));
            } else if use_hoisted_prefill {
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
                        self.d_f2.as_device_ptr(),
                        sub_m,
                        hi,
                    )?;
                    self.launch_hc_post_slice(
                        self.d_f2.as_device_ptr(),
                        self.d_f3m.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64,
                        l_comb_norm,
                        sub0,
                        sub_m,
                    )?;
                    sub0 += sub_m;
                }
            }
            let up_us = t_up.elapsed().as_micros() as u64;
            prof.up_post_us += up_us;
            step_telem.gpu_trunk_us = step_telem.gpu_trunk_us.saturating_add(up_us);
        }

        if let Some(cs) = capture_set {
            self.decode_graphs.insert(m, cs);
        }

        if self.vcache.n_slots > 0 {
            self.poll_vcache_completions()?;
            self.vcache.advance_step();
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
            return Ok(Vec::new());
        }

        let t_head = Instant::now();
        let n_emit = step.logit_rows.len();
        let full_seq_rows =
            n_emit == m && step.logit_rows.iter().enumerate().all(|(i, &r)| i == r);

        if full_seq_rows && m <= MAX_LOGIT_ROWS {
            if is_graph_size {
                let need_cap = self
                    .decode_graphs
                    .get(&m)
                    .map(|g| g.head.is_none())
                    .unwrap_or(false);
                if need_cap {
                    self.stream.begin_capture()?;
                    self.launch_head_full(self.d_x.as_device_ptr(), m, hi)?;
                    let hg = self.stream.end_capture_instantiate()?;
                    hg.launch(&self.stream)?;
                    if let Some(gs) = self.decode_graphs.get_mut(&m) {
                        gs.head = Some(hg);
                    }
                } else if let Some(ref hg) = self.decode_graphs[&m].head {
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

        // SAFETY: h_logits holds MAX_LOGIT_ROWS * cfg.vocab f32 elements and n_emit <= MAX_LOGIT_ROWS.
        let logits_s = unsafe {
            core::slice::from_raw_parts_mut(
                self.h_logits.as_mut_ptr() as *mut f32,
                n_emit * cfg.vocab,
            )
        };
        self.d_logits
            .download_at_async(0, logits_s, &self.stream)?;
        self.stream.synchronize()?;
        let head_us = t_head.elapsed().as_micros() as u64;
        prof.head_us += head_us;
        step_telem.gpu_trunk_us = step_telem.gpu_trunk_us.saturating_add(head_us);
        step_telem.vram_bytes_moved = step_telem
            .vram_bytes_moved
            .saturating_add(self.head.lm_head.bytes as u64);
        step_telem.pcie_bytes_moved = step_telem
            .pcie_bytes_moved
            .saturating_add((n_emit * cfg.vocab * 4) as u64);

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
        Ok(logits_s.to_vec())
    }

    pub fn argmax_gpu(&self, m: usize) -> Result<Vec<i32>, String> {
        if m == 0 || m > MAX_LOGIT_ROWS {
            return Err(format!("argmax_gpu m={m} out of 1..={MAX_LOGIT_ROWS}"));
        }
        let v = self.weights.manifest.config.vocab as i32;
        let (mut pl, mut po, mut v_i, mut m_i) = (
            self.d_logits.as_device_ptr(),
            self.d_argmax.as_device_ptr(),
            v,
            m as i32,
        );
        // SAFETY: d_logits holds m * v f32s and d_argmax holds m i32s for m <= MAX_LOGIT_ROWS.
        unsafe {
            let mut a: [*mut c_void; 4] = [
                &mut pl as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
            ];
            self.kernels
                .k_argmax
                .launch((m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
        }
        let mut out = vec![0i32; m];
        self.d_argmax.download_at_async(0, &mut out, &self.stream)?;
        self.stream.synchronize()?;
        Ok(out)
    }

    pub fn snapshot_swa_for_spec(&mut self, swa_slots: &[usize]) -> Result<(), String> {
        let Some(ref dfly) = self.dfly else {
            return Ok(());
        };
        let n_swa = self.kv_pool.n_swa_layers;
        let n_slots = swa_slots.len().min(DFLY_KMAX);
        if n_swa == 0 || n_slots == 0 {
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
        self.kv_pool.rollback_seq(seq, new_len);
        if has_dfly {
            self.telemetry.dfly2_us = self
                .telemetry
                .dfly2_us
                .saturating_add(t_dfly.elapsed().as_micros() as u64);
        }
        Ok(())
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
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cfg = self.cfg();
        let dl = &dfly.layers[d];
        let draft_kv_ptr = dfly.d_draft_kv.as_device_ptr() + (d * DFLY_BMAX * sb) as u64;

        {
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
        }

        let prep_attn = self.prepare_linear_input(self.d_cur.as_device_ptr(), b, dl.q_a.k, hi)?;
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

        {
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
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cfg = self.cfg();
        let dl = &dfly.layers[d];

        {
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
        }

        self.desc_linear_t(
            &dl.o_proj,
            self.d_q_b.as_device_ptr(),
            self.d_o_proj.as_device_ptr(),
            b,
            hi,
        )?;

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

        {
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
        }
        let prep_mlp =
            self.prepare_linear_input(self.d_cur.as_device_ptr(), b, dl.mlp_gate.k, hi)?;
        self.desc_linear_prepared_t(
            prep_mlp,
            &dl.mlp_gate,
            self.d_cur.as_device_ptr(),
            self.d_mlp_g.as_device_ptr(),
            b,
            hi,
        )?;
        self.desc_linear_prepared_t(
            prep_mlp,
            &dl.mlp_up,
            self.d_cur.as_device_ptr(),
            self.d_mlp_u.as_device_ptr(),
            b,
            hi,
        )?;
        {
            let mut n_sw = (b * DFLY_MLP_INTER) as i32;
            let (mut pg, mut pu, mut ph) = (
                self.d_mlp_g.as_device_ptr(),
                self.d_mlp_u.as_device_ptr(),
                self.d_mlp_h.as_device_ptr(),
            );
            // SAFETY: d_mlp_{g,u,h} hold at least b * DFLY_MLP_INTER elements.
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
            self.d_mlp_h.as_device_ptr(),
            self.d_o_proj.as_device_ptr(),
            b,
            hi,
        )?;
        {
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
        }
        Ok(())
    }

    fn launch_dfly_final_topn(
        &self,
        b: usize,
        k_req: usize,
        cand_n: usize,
        has_lm_code: bool,
        hi: bool,
        fp16_i: i32,
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        let cfg = self.cfg();
        {
            let (mut px, mut pw, mut po) = (
                dfly.d_h.as_device_ptr(),
                dfly.final_norm_ptr,
                dfly.d_hf.as_device_ptr(),
            );
            let (mut d_i, mut m_i, mut eps, mut fr) =
                (DFLY_HIDDEN as i32, b as i32, cfg.rms_eps, fp16_i);
            // SAFETY: dfly.d_h, final_norm_ptr, and dfly.d_hf hold b rows of DFLY_HIDDEN.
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
        if has_lm_code && cand_n > 0 {
            let hf_draft_ptr = dfly.d_hf.as_device_ptr() + (DFLY_HIDDEN * 4) as u64;
            self.trunk_linear_t(
                &self.head.lm_head,
                hf_draft_ptr,
                self.d_logits.as_device_ptr(),
                k_req,
                hi,
            )?;
            let (mut plog, mut pcand) =
                (self.d_logits.as_device_ptr(), dfly.d_cand.as_device_ptr());
            let (mut v_i, mut k_i, mut n_i) = (cfg.vocab as i32, k_req as i32, cand_n as i32);
            // SAFETY: d_logits holds k_req * vocab f32s and dfly.d_cand holds k_req * cand_n i32s.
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
        {
            let (mut px, mut pw, mut po) = (
                dfly.d_h.as_device_ptr(),
                dfly.mtp_enorm_ptr,
                dfly.d_hcin.as_device_ptr(),
            );
            let (mut d_i, mut m_i, mut eps, mut fr) =
                (DFLY_HIDDEN as i32, 1i32, cfg.rms_eps, fp16_i);
            // SAFETY: dfly.d_h, mtp_enorm_ptr, and dfly.d_hcin hold DFLY_HIDDEN elements.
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
            let (mut ph, mut pnw, mut po2) = (
                self.d_o_proj.as_device_ptr(),
                dfly.mtp_hnorm_ptr,
                dfly.d_hcin.as_device_ptr() + (DFLY_HIDDEN * 4) as u64,
            );
            // SAFETY: d_o_proj staged hidden row, mtp_hnorm_ptr, and second half of d_hcin hold DFLY_HIDDEN elements.
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut ph as *mut _ as *mut c_void,
                    &mut pnw as *mut _ as *mut c_void,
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
            self.desc_linear_t(
                &dfly.mtp_eh_proj,
                dfly.d_hcin.as_device_ptr(),
                self.d_cur.as_device_ptr(),
                1,
                hi,
            )?;
            let (mut pdst, mut pgate, mut pdel) = (
                dfly.d_h.as_device_ptr(),
                dfly.mtp_gate_ptr,
                self.d_cur.as_device_ptr(),
            );
            let mut d_i = DFLY_HIDDEN as i32;
            // SAFETY: dfly.d_h, mtp_gate_ptr, and d_cur hold DFLY_HIDDEN elements.
            unsafe {
                let mut a: [*mut c_void; 4] = [
                    &mut pdst as *mut _ as *mut c_void,
                    &mut pgate as *mut _ as *mut c_void,
                    &mut pdel as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_dfly_mtp_add.launch(
                    (((DFLY_HIDDEN + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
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
        self.desc_linear_prepared_t(
            prep_hc,
            &dfly.hc_gate,
            dfly.d_hcin.as_device_ptr(),
            self.d_mlp_g.as_device_ptr(),
            1,
            hi,
        )?;
        self.desc_linear_prepared_t(
            prep_hc,
            &dfly.hc_up,
            dfly.d_hcin.as_device_ptr(),
            self.d_mlp_u.as_device_ptr(),
            1,
            hi,
        )?;
        {
            let mut n_sw = DFLY_HIDDEN as i32;
            let (mut pg, mut pu, mut ph) = (
                self.d_mlp_g.as_device_ptr(),
                self.d_mlp_u.as_device_ptr(),
                self.d_mlp_h.as_device_ptr(),
            );
            // SAFETY: d_mlp_{g,u,h} hold at least DFLY_HIDDEN elements.
            unsafe {
                let mut a: [*mut c_void; 4] = [
                    &mut pg as *mut _ as *mut c_void,
                    &mut pu as *mut _ as *mut c_void,
                    &mut ph as *mut _ as *mut c_void,
                    &mut n_sw as *mut _ as *mut c_void,
                ];
                self.kernels.k_swiglu_unclamped.launch(
                    (((DFLY_HIDDEN + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }
        self.desc_linear_t(
            &dfly.hc_down,
            self.d_mlp_h.as_device_ptr(),
            self.d_o_proj.as_device_ptr(),
            1,
            hi,
        )?;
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
        if let Some(lm_code_i) = lm_code_opt.filter(|_| cand_n > 0) {
            let cand_off = (j - 1) * cand_n * 4;
            let (mut pw, mut pcand, mut px, mut pout) = (
                self.head.lm_head.dev_ptr,
                dfly.d_cand.as_device_ptr() + cand_off as u64,
                dfly.d_hcorr.as_device_ptr(),
                dfly.d_cscore.as_device_ptr(),
            );
            let (mut n_i, mut hid_i, mut cid_i) = (cand_n as i32, DFLY_HIDDEN as i32, lm_code_i);
            // SAFETY: lm_head, dfly.d_cand slice, dfly.d_hcorr, and dfly.d_cscore hold cand_n candidates.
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
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dfly_body(
        &self,
        b: usize,
        k_req: usize,
        sb: usize,
        cand_n: usize,
        use_topn: bool,
        hi: bool,
        fp16_i: i32,
        kv_q8_i: i32,
        theta_sparse: f32,
    ) -> Result<(), String> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| "missing dfly state".to_string())?;
        self.launch_dfly_mtp_fuse(b, hi, fp16_i)?;
        for d in 0..DFLY_NUM_LAYERS {
            let dl = &dfly.layers[d];
            let target_kv_ptr = self.layers[DFLY_TARGET_KV_LAYERS[d]].kv_cache_ptr;
            let draft_kv_ptr = dfly.d_draft_kv.as_device_ptr() + (d * DFLY_BMAX * sb) as u64;
            self.launch_dfly_layer_pre_attn(d, b, sb, hi, fp16_i, kv_q8_i, theta_sparse)?;
            {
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
            self.launch_dfly_layer_post_attn(d, b, hi, fp16_i)?;
        }
        self.launch_dfly_final_topn(b, k_req, cand_n, use_topn, hi, fp16_i)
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
        let k_req = max_draft.min(self.dfly_max_k).min(DFLY_KMAX);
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
        let b = k_req + 1;
        let max_blocks = self.kv_pool.max_dsa_blocks.max(1);
        let theta_sparse = cfg.theta_sparse as f32;

        {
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

            let bt_len = seq.block_table.len().min(max_blocks);
            if bt_len > 0 {
                // SAFETY: h_block_tables holds at least bt_len <= max_blocks i32 elements.
                let bt_s = unsafe {
                    core::slice::from_raw_parts_mut(
                        self.h_block_tables.as_mut_ptr() as *mut i32,
                        bt_len,
                    )
                };
                for (bi, &bid) in seq.block_table[..bt_len].iter().enumerate() {
                    bt_s[bi] = bid as i32;
                }
                self.d_block_tables.upload_async(bt_s, &self.stream)?;
            }
        }

        let has_dfly_graph = self.use_cuda_graphs && self.dfly_graphs.contains_key(&k_req);
        let mut cap_graph_set: Option<DflyGraphSet> = None;

        let lm_code_opt = if self.head.lm_head.format == WeightFormat::F32 {
            Some(0i32)
        } else {
            weight_fmt_to_sk(self.head.lm_head.format)
                .ok()
                .map(|c| c as i32)
        };
        let cand_n = DFLY_TOPN_CANDS.min(cfg.vocab);
        let mut lm_head_reads = 0u64;

        {
            let dfly = self
                .dfly
                .as_ref()
                .ok_or_else(|| "missing dfly state".to_string())?;
            let h_slot_src =
                dfly.d_h_slots.as_device_ptr() + (seq.swa_ring_id * DFLY_HIDDEN * 4) as u64;
            self.d_o_proj
                .copy_from_dev_async(0, h_slot_src, DFLY_HIDDEN * 4, &self.stream)?;

            if has_dfly_graph {
                self.dfly_graphs[&k_req].body.launch(&self.stream)?;
            } else if self.use_cuda_graphs {
                self.stream.begin_capture()?;
                self.launch_dfly_body(
                    b,
                    k_req,
                    sb,
                    cand_n,
                    lm_code_opt.is_some(),
                    hi,
                    fp16_i,
                    kv_q8_i,
                    theta_sparse,
                )?;
                let body = self.stream.end_capture_instantiate()?;
                body.launch(&self.stream)?;
                let mut hc_steps = Vec::with_capacity(k_req);
                for _ in 0..k_req {
                    hc_steps.push(None);
                }
                cap_graph_set = Some(DflyGraphSet {
                    body,
                    hc_conf_enabled: self.dfly_conf_threshold > 0.0,
                    hc_steps,
                });
            } else {
                self.launch_dfly_body(
                    b,
                    k_req,
                    sb,
                    cand_n,
                    lm_code_opt.is_some(),
                    hi,
                    fp16_i,
                    kv_q8_i,
                    theta_sparse,
                )?;
            }
        }

        if let Some(gs) = cap_graph_set {
            self.dfly_graphs.insert(k_req, gs);
        }
        if lm_code_opt.is_some() && cand_n > 0 {
            lm_head_reads = lm_head_reads.saturating_add(self.head.lm_head.bytes as u64);
            let dfly = self
                .dfly
                .as_ref()
                .ok_or_else(|| "missing dfly state".to_string())?;
            // SAFETY: dfly.h_cand holds DFLY_KMAX * DFLY_TOPN_CANDS >= k_req * cand_n i32 elements.
            let c_ids_all = unsafe {
                core::slice::from_raw_parts_mut(
                    dfly.h_cand.as_ptr() as *mut i32,
                    k_req * cand_n,
                )
            };
            dfly.d_cand.download_at_async(0, c_ids_all, &self.stream)?;
        }

        let mut prev_tok = anchor_tok;
        let mut drafted = Vec::with_capacity(k_req);
        let greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        let conf_enabled = self.dfly_conf_threshold > 0.0;
        for j in 1..=k_req {
            let _ = self.stage_embed_tokens(&[prev_tok], DFLY_BMAX + j - 1)?;
            let check_conf = conf_enabled;
            let hc_graph_ready = self.use_cuda_graphs
                && self
                    .dfly_graphs
                    .get(&k_req)
                    .is_some_and(|gs| gs.hc_conf_enabled == conf_enabled && gs.hc_steps[j - 1].is_some());
            if hc_graph_ready {
                self.dfly_graphs[&k_req].hc_steps[j - 1]
                    .as_ref()
                    .ok_or_else(|| format!("missing dfly hc graph k={k_req} j={j}"))?
                    .launch(&self.stream)?;
            } else if self.use_cuda_graphs
                && self
                    .dfly_graphs
                    .get(&k_req)
                    .is_some_and(|gs| gs.hc_conf_enabled == conf_enabled)
            {
                self.stream.begin_capture()?;
                self.launch_dfly_hc_step(j, check_conf, cand_n, lm_code_opt, hi, fp16_i)?;
                let g = self.stream.end_capture_instantiate()?;
                g.launch(&self.stream)?;
                if let Some(gs) = self.dfly_graphs.get_mut(&k_req) {
                    gs.hc_steps[j - 1] = Some(g);
                }
            } else {
                self.launch_dfly_hc_step(j, check_conf, cand_n, lm_code_opt, hi, fp16_i)?;
            }

            if check_conf {
                let dfly = self
                    .dfly
                    .as_ref()
                    .ok_or_else(|| "missing dfly state".to_string())?;
                // SAFETY: dfly.h_conf holds 1 f32 in pinned host memory exclusively used by this D2H copy.
                let conf_s = unsafe {
                    core::slice::from_raw_parts_mut(dfly.h_conf.as_ptr() as *mut f32, 1)
                };
                dfly.d_conf.download_at_async(0, conf_s, &self.stream)?;
            }

            let cand_res = if lm_code_opt.is_some() && cand_n > 0 {
                let mut stop_low_conf = false;
                {
                    let dfly = self
                        .dfly
                        .as_ref()
                        .ok_or_else(|| "missing dfly state".to_string())?;
                    // SAFETY: dfly.h_cscore holds DFLY_TOPN_CANDS >= cand_n f32 elements.
                    let c_sc = unsafe {
                        core::slice::from_raw_parts_mut(
                            dfly.h_cscore.as_ptr() as *mut f32,
                            cand_n,
                        )
                    };
                    dfly.d_cscore.download_at_async(0, c_sc, &self.stream)?;
                    self.stream.synchronize()?;
                    if check_conf {
                        // SAFETY: stream synchronized; dfly.h_conf holds 1 valid f32 written by d_conf D2H.
                        let conf_val = unsafe { *(dfly.h_conf.as_ptr() as *const f32) };
                        if !dfly_should_accept_conf(conf_val, self.dfly_conf_threshold) {
                            stop_low_conf = true;
                        }
                    }
                    if !stop_low_conf {
                        // SAFETY: stream synchronized; dfly.h_cand holds k_req * cand_n valid i32s downloaded after body.
                        let c_ids = unsafe {
                            core::slice::from_raw_parts(
                                (dfly.h_cand.as_ptr() as *const i32).add((j - 1) * cand_n),
                                cand_n,
                            )
                        };
                        self.dfly_cand_ids[..cand_n].copy_from_slice(c_ids);
                        self.dfly_cand_scores[..cand_n].copy_from_slice(c_sc);
                    }
                }
                if stop_low_conf {
                    break;
                }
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
            } else {
                if check_conf {
                    self.stream.synchronize()?;
                    let dfly = self
                        .dfly
                        .as_ref()
                        .ok_or_else(|| "missing dfly state".to_string())?;
                    // SAFETY: stream synchronized; dfly.h_conf holds 1 valid f32 written by d_conf D2H.
                    let conf_val = unsafe { *(dfly.h_conf.as_ptr() as *const f32) };
                    if !dfly_should_accept_conf(conf_val, self.dfly_conf_threshold) {
                        break;
                    }
                }
                let hcorr_ptr = self
                    .dfly
                    .as_ref()
                    .ok_or_else(|| "missing dfly state".to_string())?
                    .d_hcorr
                    .as_device_ptr();
                self.trunk_linear_t(
                    &self.head.lm_head,
                    hcorr_ptr,
                    self.d_logits.as_device_ptr(),
                    1,
                    hi,
                )?;
                lm_head_reads = lm_head_reads.saturating_add(self.head.lm_head.bytes as u64);
                if greedy {
                    let tok = self.argmax_gpu(1)?[0];
                    DraftCandidate {
                        token_id: tok,
                        q_dist: Vec::new(),
                    }
                } else {
                    // SAFETY: h_logits holds MAX_LOGIT_ROWS * cfg.vocab f32 elements.
                    let logits_s = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_logits.as_mut_ptr() as *mut f32,
                            cfg.vocab,
                        )
                    };
                    self.d_logits.download_at_async(0, logits_s, &self.stream)?;
                    self.stream.synchronize()?;
                    let probs = compute_target_probs(logits_s, sampling);
                    let q_dist: Vec<(i32, f32)> =
                        probs.iter().map(|&(id, p)| (id as i32, p as f32)).collect();
                    let tok = sample_q_dist(&q_dist, rng_state);
                    DraftCandidate {
                        token_id: tok,
                        q_dist,
                    }
                }
            };
            prev_tok = cand_res.token_id;
            drafted.push(cand_res);
        }

        self.telemetry.dfly2_us = self
            .telemetry
            .dfly2_us
            .saturating_add(t_dfly.elapsed().as_micros() as u64);
        self.telemetry.vram_bytes_moved = self
            .telemetry
            .vram_bytes_moved
            .saturating_add(self.dfly_weight_bytes)
            .saturating_add(lm_head_reads);
        Ok(drafted)
    }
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
